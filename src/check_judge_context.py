import os
import sys
import json
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_counterfactual_split import logit, precompute, measures, KEYS

SCORES = [
    ('P(TRUE) (2c)', lambda s: s['C']),
    ('judge on the step (2a)', lambda s: s['J']),
    ('step sensitivity', lambda s: (s['J'] - s['Pbar']) if s['Pbar'] is not None else 0.0),
    ('two judges', lambda s: s['C'] + s['J']),
    ('R-CSA (frozen formula)', lambda s: s['C'] + ((s['J'] - s['Pbar']) if s['Pbar'] is not None else 0.0)
     + s['a'] - 2 * s['F']),
]


def ok(path):
    return {r['id']: r for r in json.load(open(path, encoding='utf-8')) if r.get('status') == 'ok'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--cond', nargs=3, action='append', required=True, metavar=('NAME', 'CSS', 'PTRUE'))
    ap.add_argument('--cfq', default=None)
    ap.add_argument('--ref', required=True, help='name of the reference condition')
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    names = [c[0] for c in a.cond]
    if a.ref not in names:
        raise SystemExit('--ref %s is not one of %s' % (a.ref, names))
    lab = {i: r for i, r in ok(a.labels).items() if r.get('label') is not None}
    files = {n: (ok(c), ok(p)) for n, c, p in a.cond}
    cfq = ok(a.cfq) if a.cfq else None
    ids = sorted(i for i, r in lab.items()
                 if all(i in c and i in p and len(c[i]['steps']) == len(r['steps']) == len(p[i]['steps'])
                        for c, p in files.values())
                 and (cfq is None or (i in cfq and len(cfq[i]['steps']) == len(r['steps']))))
    left = len(lab) - len(ids)
    for n, c, p in a.cond:
        r0 = next(iter(files[n][0].values()))
        q0 = next(iter(files[n][1].values()))
        print('%-10s css %s  judge %s, context %s | ptrue %s  %s' % (
            n, os.path.basename(c), r0['config'].get('judge_sha'), r0['config'].get('judge_context', 'full'),
            os.path.basename(p), {k: v for k, v in q0['config'].items() if k != 'text'}))
    nw = sum(lab[i]['label'] != -1 for i in ids)
    print('\n%d chains used (%d wrong, %d correct); %d labelled chains left out (not finished in every condition)'
          % (len(ids), nw, len(ids) - nw, left))

    chains = {}
    for n in names:
        css, pt = files[n]
        ch = []
        for i in ids:
            steps = []
            for k in range(len(lab[i]['steps'])):
                c = css[i]['steps'][k]
                ps = [x['p'] for x in c.get('alts') or [] if x.get('p') is not None]
                rg = c.get('regen') or []
                q = cfq[i]['steps'][k].get('cfq') if cfq is not None else None
                steps.append({'C': logit(pt[i]['steps'][k]['p_full']), 'J': logit(c['p']),
                              'Pbar': sum(logit(x) for x in ps) / len(ps) if ps else None,
                              'a': c.get('regen_agree', 0) / len(rg) if rg else 0.5,
                              'F': (1.0 - q) if q is not None else 0.0})
            ch.append({'id': i, 'label': lab[i]['label'], 'steps': steps})
        chains[n] = ch

    pre = {(n, s): precompute(chains[n], fn) for n in names for s, fn in SCORES}
    allidx = range(len(ids))
    print('\n%-26s' % 'score' + ''.join('  %-22s' % n for n in names))
    print('%-26s' % '' + ''.join('  %-22s' % 'chain / AUPRC / step' for _ in names))
    for s, _ in SCORES:
        cells = []
        for n in names:
            m = measures(pre[(n, s)], allidx)
            cells.append('%.3f / %.3f / %.3f' % (m['chain AUROC'], m['AUPRC'], m['step AUROC']))
        print('%-26s' % s + ''.join('  %-22s' % x for x in cells))

    lw = [k for k, i in enumerate(ids) if lab[i]['label'] != -1]
    lc = [k for k, i in enumerate(ids) if lab[i]['label'] == -1]
    rng = random.Random(42)
    samples = [[rng.choice(lw) for _ in lw] + [rng.choice(lc) for _ in lc] for _ in range(a.boot)]
    for n in names:
        if n == a.ref:
            continue
        print('\n%s minus %s (bootstrap %d; * = 95%% CI excludes 0)' % (n, a.ref, a.boot))
        print('  %-26s %-28s %-28s %-28s' % ('score', 'chain AUROC', 'AUPRC', 'step AUROC'))
        for s, _ in SCORES:
            pa, pb = pre[(n, s)], pre[(a.ref, s)]
            fa, fb = measures(pa, allidx), measures(pb, allidx)
            d = {k: [] for k in KEYS}
            for smp in samples:
                x, y = measures(pa, smp), measures(pb, smp)
                for k in KEYS:
                    if x[k] is not None and y[k] is not None:
                        d[k].append(x[k] - y[k])
            cells = []
            for k in KEYS:
                v = sorted(d[k])
                lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
                cells.append('%+.3f [%+.3f, %+.3f]%s' % (fa[k] - fb[k], lo, hi, ' *' if lo > 0 or hi < 0 else ''))
            print('  %-26s %-28s %-28s %-28s' % ((s,) + tuple(cells)))


if __name__ == '__main__':
    main()
