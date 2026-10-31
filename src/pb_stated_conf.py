import os
import re
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb_common as pc

PROMPTS = {'none': 'step_stated_conf.md', 'full': 'step_stated_conf_context.md'}


def parse_conf(text):
    m = re.search(r'(\d+(?:\.\d+)?|\.\d+)\s*(%?)', text or '')
    if not m:
        return None
    v = float(m.group(1))
    if m.group(2) == '%' or 1 < v <= 100:
        v /= 100.0
    return v if 0.0 <= v <= 1.0 else None


def fill(prompt, problem, prior, step):
    pr = ('Previous steps:\n' + '\n'.join('  %d. %s' % (j, s) for j, s in enumerate(prior, 1))
          if prior else 'Previous steps: (none)')
    return prompt.replace('<<QUESTION>>', problem).replace('<<PRIOR>>', pr).replace('<<STEP>>', step)


def run(asker, prompt, rec, inner, cfg, temperature):
    out = {k: rec[k] for k in ('id', 'subset', 'generator', 'label')}
    out.update(model=asker.model, config=cfg)
    steps = [' '.join(s.split()) for s in rec['steps']]

    def one(k):
        user = fill(prompt, rec['problem'], steps[:k], steps[k])
        try:
            reply = ''
            for _ in range(2):
                reply = asker.ask(None, user, max_tokens=12, temperature=temperature)
                v = parse_conf(reply)
                if v is not None:
                    return k, v, reply, None
            return k, None, reply, None
        except pc.APIGaveUp as e:
            return k, None, None, str(e)[:200]
    with ThreadPoolExecutor(max_workers=inner) as ex:
        res = list(ex.map(one, range(len(steps))))
    errs = [e for _, _, _, e in res if e]
    out['steps'] = [{'i': k, 'conf': v, 'reply': rp} for k, v, rp, _ in res]
    out['unparsed'] = sum(v is None and e is None for _, v, _, e in res)
    if errs:
        out.update(status='error', error='; '.join(errs)[:1000])
    else:
        out['status'] = 'ok'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', required=True, choices=sorted(pc.APIS))
    ap.add_argument('--generator', required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--from-json', required=True, help='pb_solve.py output')
    ap.add_argument('--subsets', default='gsm8k')
    ap.add_argument('--out', required=True)
    ap.add_argument('--context', default='none', choices=sorted(PROMPTS))
    ap.add_argument('--temperature', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--inner', type=int, default=6)
    ap.add_argument('--or-provider', default=None)
    ap.add_argument('--quant', default=None)
    ap.add_argument('--max-attempts', type=int, default=3)
    ap.add_argument('--price', default=None, help='USD per million tokens IN,OUT')
    a = ap.parse_args()
    pin, pout = ([float(x) for x in a.price.split(',')] if a.price else (None, None))
    model = pc.model_for(a.api, a.generator, a.model)
    data = pc.load_processbench([s.strip() for s in a.subsets.split(',')], a.generator, a.from_json)
    if not data:
        raise SystemExit('no chains for %s in %s' % (a.generator, a.from_json))
    asker = pc.Asker(pc.make_client(a.api), model, pc.provider_body(a.api, a.or_provider, a.quant))
    prompt, sha = pc.load_prompt(PROMPTS[a.context])
    cfg = {'stated_conf_sha': sha, 'context': a.context, 'temperature': a.temperature}
    done = {r['id']: r for r in json.load(open(a.out, encoding='utf-8'))} if os.path.exists(a.out) else {}
    done = {i: r for i, r in done.items() if r.get('config') == cfg}
    todo = [r for r in data if done.get(r['id'], {}).get('status') != 'ok'
            and done.get(r['id'], {}).get('attempts', 0) < a.max_attempts]
    print('stated confidence | %s | context %s, T=%g | %d chains, %d to run'
          % (model, a.context, a.temperature, len(data), len(todo)), flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run, asker, prompt, r, a.inner, cfg, a.temperature) for r in todo]
        for f in as_completed(futs):
            r = f.result()
            r['attempts'] = done.get(r['id'], {}).get('attempts', 0) + 1
            done[r['id']] = r
            pc.save_json(a.out, list(done.values()))
            print('  %-14s %-5s unparsed %d | %.0fs | %s' % (r['id'], r['status'], r.get('unparsed', 0),
                  time.time() - t0, pc.spend(asker.tokens, pin, pout)), flush=True)
    pc.save_json(a.out, list(done.values()))
    ok = [r for r in done.values() if r.get('status') == 'ok']
    vals = [s['conf'] for r in ok for s in r['steps'] if s['conf'] is not None]
    nst = sum(len(r['steps']) for r in ok)
    print('saved %d ok, %d error | steps %d, unparsed %d | distinct values %d, share 1.0: %.0f%% | api errors %s | %s'
          % (len(ok), len(done) - len(ok), nst, nst - len(vals), len(set(vals)),
             100.0 * sum(v == 1.0 for v in vals) / max(1, len(vals)), asker.errors or '{}',
             pc.spend(asker.tokens, pin, pout)), flush=True)


if __name__ == '__main__':
    main()
