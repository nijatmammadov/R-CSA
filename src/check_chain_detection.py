import os
import sys
import json
import random
import argparse
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import css_eval as E
import final_table as F
from check_counterfactual_split import auroc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT_A_STEP = 10 ** 6


def chain_scores(ch, src, fn):
    out = {}
    for c in ch:
        v = [x for _, x in F.step_scores(c, src, fn, None) if x is not None]
        out[c['id']] = -min(v) if v else float('-inf')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--solved', required=True)
    ap.add_argument('--css', required=True)
    ap.add_argument('--ptrue', required=True)
    ap.add_argument('--feng', required=True)
    ap.add_argument('--cfq', default=None)
    ap.add_argument('--stated', default=None)
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()

    recs = [r for r in json.load(open(a.solved, encoding='utf-8')) if r.get('status') == 'ok']
    for r in recs:
        r['label'] = -1 if r.get('answer_correct') else NOT_A_STEP
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8')
    json.dump(recs, tmp)
    tmp.close()
    try:
        ch, missing, _ = E.load(tmp.name, a.css, a.feng, None, None, a.ptrue, a.cfq)
    finally:
        os.unlink(tmp.name)
    for c in ch:
        if c['label'] != -1:
            c['label'] = NOT_A_STEP
    if a.stated:
        conf = {r['id']: r for r in json.load(open(a.stated, encoding='utf-8')) if r.get('status') == 'ok'}
        gone = [c['id'] for c in ch if c['id'] not in conf or len(conf[c['id']]['steps']) != c['n_steps']]
        ch = [c for c in ch if c['id'] not in gone]
        missing = list(missing) + gone
        for c in ch:
            for i, r in c['css'].items():
                v = conf[c['id']]['steps'][i]['conf']
                r['V'] = E.lg(v) if v is not None else None
    nw = sum(c['label'] != -1 for c in ch)
    print('%d chains (%d with a wrong answer, %d right)%s' % (len(ch), nw, len(ch) - nw,
          '; %d left out (not finished in every run)' % len(missing) if missing else ''))

    wF = json.load(open(os.path.join(ROOT, 'results/dev/css_frozen_llama31-8b.json'), encoding='utf-8'))['Feng (2025)']['param']
    kappa = 2.0 if a.cfq else 0.0
    sens = lambda r: E.delta(r, 'logodds') if r.get('alts') and r.get('p') is not None else 0.0
    rest = lambda r: E.agreement(r) - (kappa * (1.0 - r['cfq']) if kappa and r.get('cfq') is not None else 0.0)
    M = [('R-CSA, Conf = P(TRUE)', 'css', lambda r, _: E.s_css_full(r, (1.0, 1.0, 0.0, kappa)))]
    if a.stated:
        M.append(('R-CSA, Conf = stated confidence', 'css',
                  lambda r, _: None if r.get('V') is None else r['V'] + sens(r) + rest(r)))
    feng = ('Feng (2025)', 'feng', lambda r, _: E.s_feng(r, wF))

    wrong = [c for c in ch if c['label'] != -1]
    right = [c for c in ch if c['label'] == -1]
    rng = random.Random(42)
    samples = [([rng.choice(wrong) for _ in wrong], [rng.choice(right) for _ in right]) for _ in range(a.boot)]
    fs = chain_scores(ch, feng[1], feng[2])
    au = lambda s, w, r: auroc([s[c['id']] for c in w], [s[c['id']] for c in r])
    print('\nDetection without a threshold: chain AUROC')
    print('  %-34s %.3f' % (feng[0], au(fs, wrong, right)))
    for n, src, fn in M:
        s = chain_scores(ch, src, fn)
        d = sorted(au(s, w, r) - au(fs, w, r) for w, r in samples)
        lo, hi = d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]
        print('  %-34s %.3f   minus Feng %+.3f [%+.3f, %+.3f]%s' % (n, au(s, wrong, right), au(s, wrong, right) - au(fs, wrong, right),
              lo, hi, ' *' if lo > 0 or hi < 0 else ''))

    def row(n, st):
        print('  %-34s %3d/%3d/%3d/%3d  %.2f  %.2f  %.2f  %.2f  %.2f  %.2f'
              % (n, st['flagged_wrong'], st['n_wrong'] - st['flagged_wrong'], st['n_cor'] - st['clean'], st['clean'],
                 st['acc'], st['prec'] or 0, st['rec'], st['f1'], st['spec'], (st['rec'] + st['spec']) / 2))
    print('\nWith a 5-fold CV threshold (recall >= 0.8)')
    print('  %-34s %-15s %5s %5s %5s %5s %5s %8s' % ('method', 'TP/FN/FP/TN', 'acc', 'prec', 'rec', 'F1', 'spec', 'bal.acc'))
    for n, src, fn in M + [feng]:
        row(n, F.stats(ch, E.cv_preds(ch, src, fn, [None], 'recall:0.8', 5)))
    rs = []
    for seed in range(20):
        g = random.Random(seed)
        for c in ch:
            for r in c['css'].values():
                r['_r'] = g.random()
        rs.append(F.stats(ch, E.cv_preds(ch, 'css', lambda r, _: r['_r'], [None], 'recall:0.8', 5)))
    m = {k: sum((s[k] or 0) for s in rs) / len(rs) for k in ('acc', 'prec', 'rec', 'f1', 'spec')}
    print('  %-34s %-15s  %.2f  %.2f  %.2f  %.2f  %.2f  %.2f' % ('random score (20 seeds)', '', m['acc'], m['prec'], m['rec'],
          m['f1'], m['spec'], (m['rec'] + m['spec']) / 2))
    row('flag every chain', F.stats(ch, {c['id']: 0 for c in ch}))


if __name__ == '__main__':
    main()
