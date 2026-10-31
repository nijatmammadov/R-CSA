import os
import sys
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb_common as pc
from css import Failed, letter_prob


class Rejudge:
    def __init__(self, judge, inner):
        self.j, self.inner = judge, inner
        self.prompt, self.sha = pc.load_prompt('css_judge_alone.md')
        self.lock = threading.Lock()
        self.unread = 0

    def judge(self, step):
        user = self.prompt.replace('<<STEP>>', step)
        for _ in range(2):
            _, tops = self.j.ask_logprobs(None, user, top=20, max_tokens=1)
            p = letter_prob(tops)
            if p is not None:
                return p
            with self.lock:
                self.unread += 1
        raise Failed('no A/B among the top logprobs (top: %s)' % ', '.join('%r' % t for t, _ in tops[:5]))

    def run(self, prev, cfg):
        out = {k: v for k, v in prev.items() if k not in ('steps', 'status', 'error', 'attempts', 'config', 'unscored')}
        out['config'] = cfg
        rows = []
        for r in prev['steps']:
            row = dict(r, p=None, p_cf=None)
            row['alts'] = [dict(a, p=None) for a in r.get('alts') or []]
            rows.append(row)
        jobs = [(k, None) for k in range(len(rows))] + \
               [(k, j) for k, row in enumerate(rows) for j in range(len(row['alts']))]

        def go(job):
            k, j = job
            text = rows[k]['text'] if j is None else rows[k]['alts'][j]['text']
            try:
                return job, self.judge(text), None
            except (Failed, pc.APIGaveUp) as e:
                return job, None, e
        errs, unscored = [], []
        with ThreadPoolExecutor(max_workers=self.inner) as ex:
            for (k, j), v, e in ex.map(go, jobs):
                if j is None:
                    if e is not None:
                        errs.append('step %d p: %s' % (k, str(e)[:200]))
                    rows[k]['p'] = v
                elif e is None:
                    rows[k]['alts'][j]['p'] = v
                elif isinstance(e, Failed):
                    unscored.append('step %d alt %d' % (k, j))
                else:
                    errs.append('step %d alt %d: %s' % (k, j, str(e)[:200]))
        for row in rows:
            row['alts'] = [x for x in row['alts'] if x['p'] is not None]
        out.update(steps=rows, unscored=unscored)
        if errs:
            out.update(status='error', error='; '.join(errs)[:1500])
        else:
            out['status'] = 'ok'
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', required=True, choices=sorted(pc.APIS))
    ap.add_argument('--generator', required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--from-json', required=True, help='pb_solve.py output the css run was made on')
    ap.add_argument('--css', required=True, help='finished css.py output to judge again')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--inner', type=int, default=6)
    ap.add_argument('--or-provider', default=None)
    ap.add_argument('--quant', default=None)
    ap.add_argument('--max-attempts', type=int, default=3)
    ap.add_argument('--price', default=None, help='USD per million tokens IN,OUT')
    ap.add_argument('--budget', type=float, default=None, help='USD; stop after this much (needs --price)')
    a = ap.parse_args()
    pin, pout = ([float(x) for x in a.price.split(',')] if a.price else (None, None))
    if a.budget is not None and pin is None:
        raise SystemExit('--budget needs --price')

    model = pc.model_for(a.api, a.generator, a.model)
    labels = {r['id'] for r in json.load(open(a.from_json, encoding='utf-8')) if r.get('status') == 'ok'}
    prev = [r for r in json.load(open(a.css, encoding='utf-8')) if r.get('status') == 'ok' and r['id'] in labels]
    if not prev:
        raise SystemExit('no finished chains of %s in %s' % (a.from_json, a.css))
    if any(r.get('model') != model for r in prev):
        raise SystemExit('%s was judged by %s; the judge must be the model that wrote the chain (%s)'
                         % (a.css, prev[0].get('model'), model))
    judge = pc.Asker(pc.make_client(a.api), model, pc.provider_body(a.api, a.or_provider, a.quant))
    try:
        judge.ask_logprobs(None, 'Is 2 + 2 = 4? (A) Yes (B) No. Answer with a single letter.', top=5, max_tokens=1)
    except pc.NoLogprobs as e:
        raise SystemExit('needs token logprobs: %s' % e)
    rj = Rejudge(judge, a.inner)
    cfg = dict(prev[0]['config'], judge_sha=rj.sha, judge_context='none', probes_from=os.path.basename(a.css),
               providers={'judge': a.or_provider})

    done = {r['id']: r for r in json.load(open(a.out, encoding='utf-8'))} if os.path.exists(a.out) else {}
    done = {i: r for i, r in done.items() if r.get('config') == cfg}
    todo = [r for r in prev if done.get(r['id'], {}).get('status') != 'ok'
            and done.get(r['id'], {}).get('attempts', 0) < a.max_attempts]
    print('re-judge without context | %s | %d chains from %s, %d to run' % (model, len(prev), a.css, len(todo)), flush=True)
    t0, stopped = time.time(), None
    for st in range(0, len(todo), a.workers * 2):
        batch = todo[st:st + a.workers * 2]
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                for r in ex.map(lambda x: rj.run(x, cfg), batch):
                    r['attempts'] = done.get(r['id'], {}).get('attempts', 0) + 1
                    done[r['id']] = r
                    pc.save_json(a.out, list(done.values()))
                    usd = (judge.tokens['in'] / 1e6 * pin + judge.tokens['out'] / 1e6 * pout) if pin is not None else None
                    print('  %-14s %-5s %2d steps | %.0fs | %s' % (r['id'], r['status'], len(r.get('steps') or []),
                          time.time() - t0, pc.spend(judge.tokens, pin, pout)), flush=True)
                    if a.budget is not None and usd is not None and usd >= a.budget:
                        stopped = 'budget reached ($%.2f of $%.2f); re-run to continue' % (usd, a.budget)
        except pc.Fatal as e:
            stopped = str(e)
        recent = [done[r['id']] for r in batch if r['id'] in done]
        if stopped:
            break
        if len(recent) >= 4 and sum(r['status'] == 'error' for r in recent) > len(recent) / 2:
            stopped = 'more than half of the last batch failed: ' + '; '.join(
                '%s: %s' % (r['id'], r.get('error', '')[:150]) for r in recent if r['status'] == 'error')
            break
    pc.save_json(a.out, list(done.values()))
    ok = sum(r.get('status') == 'ok' for r in done.values())
    print('saved %d ok, %d error | unread A/B %d | api errors %s | %s'
          % (ok, len(done) - ok, rj.unread, judge.errors or '{}', pc.spend(judge.tokens, pin, pout)), flush=True)
    if stopped:
        print('STOPPED: %s' % stopped, flush=True)
        sys.exit(2)
    print('DONE -> %s' % a.out, flush=True)


if __name__ == '__main__':
    main()
