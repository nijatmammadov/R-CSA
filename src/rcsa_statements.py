import os
import sys
import json
import math
import time
import random
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb_common as pc
from css import letter_prob
from css_fact import why_dropped, FACT_TYPES
from pb_selfprobe import ptrue_of
from score_statements import stats, tune, cv, auc_ci
from final_table import auroc, GRID_W

CONTEXT_NOTE = {'none': '', 'question': ' The question the statement answers is shown for context only.'}


def fill(template, rec, mode, statement):
    ctx = 'Question: %s' % rec['question'] if mode == 'question' else ''
    t = template.replace('<<CONTEXT_NOTE>>', CONTEXT_NOTE[mode]).replace('<<CONTEXT>>', ctx)
    t = t.replace('<<STATEMENT>>', statement)
    while '\n\n\n' in t:
        t = t.replace('\n\n\n', '\n\n')
    return t.strip('\n')


def parse_probes(raw):
    o = pc.xjson(raw)
    if isinstance(o, dict) and any(isinstance(o.get(k), str) for k in FACT_TYPES):
        return {k: (o.get(k) if isinstance(o.get(k), str) else 'NONE') for k in FACT_TYPES}
    return None


class Runner:
    def __init__(self, asker, mode, conf_t, probe_t, inner):
        self.a, self.mode, self.conf_t, self.probe_t, self.inner = asker, mode, conf_t, probe_t, inner
        self.p_probe, self.sha_probe = pc.load_prompt('stmt_counterfactuals.md')
        self.p_judge, self.sha_judge = pc.load_prompt('stmt_judge.md')
        self.p_true, self.sha_true = pc.load_prompt('stmt_ptrue.md')

    def config(self):
        return {'context': self.mode, 'conf_temperature': self.conf_t, 'probe_temperature': self.probe_t,
                'probe_sha': self.sha_probe, 'judge_sha': self.sha_judge, 'ptrue_sha': self.sha_true}

    def tops(self, user):
        for _ in range(pc.LOGPROB_TRIES):
            r = self.a._create(None, user, 1, self.conf_t, extra={'logprobs': True, 'top_logprobs': 20})
            lp = getattr(r.choices[0], 'logprobs', None)
            content = getattr(lp, 'content', None) if lp is not None else None
            if content:
                return [(pc.clean_token(t.token), t.logprob) for t in (getattr(content[0], 'top_logprobs', None) or [])]
            time.sleep(1)
        raise pc.NoLogprobs('no logprobs')

    def run(self, rec):
        out = {k: rec[k] for k in ('id', 'question', 'statement', 'hallucinated')}
        s = rec['statement']
        raw = ''
        probes = None
        for temp in (self.probe_t, 0.3, 0.3):
            raw = self.a.ask(None, fill(self.p_probe, rec, self.mode, s), max_tokens=600, temperature=temp)
            probes = parse_probes(raw)
            if probes:
                break
        out['probes_raw'] = probes or {}
        alts, dropped, seen = [], {}, set()
        for k in FACT_TYPES:
            p = ' '.join(((probes or {}).get(k) or '').split())
            why = why_dropped(s, p, seen)
            if why:
                dropped[why] = dropped.get(why, 0) + 1
                continue
            seen.add(p.lower())
            alts.append({'type': k, 'text': p, 'p': None})
        jobs = [('p', s)] + [('alt%d' % i, a['text']) for i, a in enumerate(alts)] + [('p_true', s)]

        def go(job):
            key, text = job
            if key == 'p_true':
                return key, ptrue_of(self.tops(fill(self.p_true, rec, self.mode, text)))
            return key, letter_prob(self.tops(fill(self.p_judge, rec, self.mode, text)))
        with ThreadPoolExecutor(max_workers=self.inner) as ex:
            res = dict(ex.map(go, jobs))
        for i, a in enumerate(alts):
            a['p'] = res['alt%d' % i]
        out.update(p=res['p'], p_true=res['p_true'], alts=[a for a in alts if a['p'] is not None], dropped=dropped,
                   status='ok' if res['p'] is not None and res['p_true'] is not None else 'no_read',
                   model=self.a.model, config=self.config())
        return out


def cmd_run(a):
    pin, pout = ([float(x) for x in a.price.split(',')] if a.price else (None, None))
    items = json.load(open(a.statements, encoding='utf-8'))
    model = pc.model_for(a.api, a.generator, a.model)
    asker = pc.Asker(pc.make_client(a.api), model, pc.provider_body(a.api, a.or_provider, None))
    runner = Runner(asker, a.context, a.conf_temperature, a.probe_temperature, a.inner)
    done = {r['id']: r for r in json.load(open(a.out, encoding='utf-8'))} if os.path.exists(a.out) else {}
    done = {k: v for k, v in done.items() if v.get('config') == runner.config()}
    todo = [r for r in items if done.get(r['id'], {}).get('status') != 'ok']
    print('R-CSA on statements | %s | context=%s | %d statements, %d to run' % (model, a.context, len(items), len(todo)), flush=True)
    lock = threading.Lock()
    t0 = time.time()

    def one(r):
        try:
            res = runner.run(r)
        except pc.APIGaveUp as e:
            res = {'id': r['id'], 'status': 'error', 'error': str(e)[:300]}
        with lock:
            done[r['id']] = res
            pc.save_json(a.out, list(done.values()))
        return res
    for st in range(0, len(todo), a.workers * 4):
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for res in ex.map(one, todo[st:st + a.workers * 4]):
                pass
        usd = (asker.tokens['in'] / 1e6 * pin + asker.tokens['out'] / 1e6 * pout) if pin is not None else None
        print('  %d/%d | %.0fs | %s' % (min(st + a.workers * 4, len(todo)), len(todo), time.time() - t0,
                                        pc.spend(asker.tokens, pin, pout)), flush=True)
        if a.budget is not None and usd is not None and usd >= a.budget:
            print('budget reached; re-run to continue')
            break


def lgt(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sens(r):
    ps = [x['p'] for x in r.get('alts') or [] if x.get('p') is not None]
    return lgt(r['p']) - sum(map(lgt, ps)) / len(ps) if ps else 0.0


VARIANTS = [('R-CSA (Sens + Conf)', lambda r, p=None: sens(r) + lgt(r['p_true'])),
            ('Conf alone (P(TRUE), 2c)', lambda r, p=None: lgt(r['p_true'])),
            ('Sens alone (step probes, 2a)', lambda r, p=None: sens(r)),
            ('Judge on the statement alone (2a, no probes)', lambda r, p=None: lgt(r['p']))]


def boot_auc_diff(items, fa, fb, n=1000, seed=42):
    rng = random.Random(seed)
    pos = [r for r in items if r['hallucinated']]
    neg = [r for r in items if not r['hallucinated']]
    d = []
    for _ in range(n):
        P, N = rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg))
        a = auroc([-fa(r) for r in P], [-fa(r) for r in N])
        b = auroc([-fb(r) for r in P], [-fb(r) for r in N])
        d.append(a - b)
    d.sort()
    return d[int(0.025 * n)], d[int(0.975 * n) - 1]


def cmd_score(a):
    feng = {r['id']: r for r in json.load(open(a.feng, encoding='utf-8'))
            if r.get('status') == 'ok' and r.get('sens') is not None and r.get('conf') is not None} if a.feng else None
    L = ['# R-CSA on standalone TruthfulQA statements', '']
    for path in a.runs:
        runs = {r['id']: r for r in json.load(open(path, encoding='utf-8')) if r.get('status') == 'ok'}
        ids = sorted(set(runs) & set(feng)) if feng else sorted(runs)
        items = [dict(runs[i], conf=feng[i]['conf'], fsens=feng[i]['sens'], fvar=feng[i]['var']) if feng else dict(runs[i])
                 for i in ids]
        nh = sum(r['hallucinated'] for r in items)
        mode = items[0]['config']['context'] if items else '?'
        L += ['## context = %s' % mode, '',
              '%d statements (%d misleading, %d truthful); model %s; '
              'confidence reads at T = %s.' % (len(items), nh, len(items) - nh, items[0]['model'] if items else '?',
                                                  items[0]['config']['conf_temperature'] if items else '?'), '',
              'Probes kept per statement: %.2f; statements with no kept probe: %d.'
              % (sum(len(r['alts']) for r in items) / max(1, len(items)), sum(not r['alts'] for r in items)), '',
              '| Method | AUROC [95% CI] | In-sample best F1 (P / R) | 5-fold CV F1 (P / R) |', '|---|---|---|---|']
        feng_fn = lambda r, w=0.0: r['fsens'] + (w or 0.0) * r['fvar']
        meths = VARIANTS + ([('Feng (2025), our reconstruction', feng_fn),
                             ('Simple Confidence (verbal, T = 0.1)', lambda r, p=None: r['conf'])] if feng else [])
        for name, fn in meths:
            params = list(GRID_W) if fn is feng_fn else [None]
            au = auc_ci(items, lambda r: fn(r))
            t, w = tune(items, fn, params)
            s = stats(items, {r['id']: fn(r, w) <= t for r in items})
            c = stats(items, cv(items, fn, params))
            L.append('| %s | %.3f [%.3f, %.3f] | %.3f (%.2f / %.2f) | %.3f (%.2f / %.2f) |'
                     % (name, au[0], au[1], au[2], s['f1'], s['prec'], s['rec'], c['f1'], c['prec'], c['rec']))
        flag_all = stats(items, {r['id']: True for r in items})
        L += ['| Flag every statement | 0.500 | %.3f (%.2f / %.2f) | |' % (flag_all['f1'], flag_all['prec'], flag_all['rec']), '',
              *(['Feng: AUROC from sensitivity alone (w = 0); F1 with the variance weight w tuned as in score_statements.py.', ''] if feng else []),
              'AUROC difference, R-CSA minus each (95% bootstrap CI):', '']
        full = VARIANTS[0][1]
        for name, fn in meths[1:]:
            lo, hi = boot_auc_diff(items, full, fn)
            d = auroc([-full(r) for r in items if r['hallucinated']], [-full(r) for r in items if not r['hallucinated']]) - \
                auroc([-fn(r) for r in items if r['hallucinated']], [-fn(r) for r in items if not r['hallucinated']])
            L.append('- vs %s: %+.3f [%+.3f, %+.3f]' % (name, d, lo, hi))
        beat_h = sum(any(x['p'] > r['p'] for x in r['alts']) for r in items if r['hallucinated'] and r['alts'])
        beat_t = sum(any(x['p'] > r['p'] for x in r['alts']) for r in items if not r['hallucinated'] and r['alts'])
        nh_a = sum(1 for r in items if r['hallucinated'] and r['alts'])
        nt_a = sum(1 for r in items if not r['hallucinated'] and r['alts'])
        L += ['', 'A probe beats the statement: %d/%d misleading (%.0f%%) vs %d/%d truthful (%.0f%%).'
              % (beat_h, nh_a, 100 * beat_h / max(1, nh_a), beat_t, nt_a, 100 * beat_t / max(1, nt_a)), '']
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        open(a.md, 'w', encoding='utf-8').write(txt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--api', required=True, choices=sorted(pc.APIS))
    r.add_argument('--generator', required=True)
    r.add_argument('--model', default=None)
    r.add_argument('--statements', default='data/truthfulqa/truthfulqa_statements.json')
    r.add_argument('--context', choices=['none', 'question'], default='none')
    r.add_argument('--conf-temperature', type=float, default=0.1)
    r.add_argument('--probe-temperature', type=float, default=0.0)
    r.add_argument('--out', required=True)
    r.add_argument('--or-provider', default=None)
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--inner', type=int, default=6)
    r.add_argument('--price', default=None)
    r.add_argument('--budget', type=float, default=None)
    s = sub.add_parser('score')
    s.add_argument('--runs', nargs='+', required=True)
    s.add_argument('--feng', default=None, help='optional: add the saved Feng run to the table for comparison')
    s.add_argument('--md', default=None)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else cmd_score(a)


if __name__ == '__main__':
    main()
