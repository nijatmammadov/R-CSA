import os
import sys
import json
import random
import argparse
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import css_eval as E
import final_table as F
from check_counterfactual_split import auroc, auprc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT_A_STEP = 10 ** 6
RCSA, PTRUE = '**R-CSA (ours)**', 'P(TRUE) alone (baseline)'


def chain_scores(ch, fn, p):
    out = {}
    for c in ch:
        v = [x for _, x in F.step_scores(c, 'css', fn, p) if x is not None]
        out[c['id']] = -min(v) if v else float('-inf')
    return out


def ranking(ch, s, idx):
    pos = [s[ch[k]['id']] for k in idx if ch[k]['label'] != -1]
    neg = [s[ch[k]['id']] for k in idx if ch[k]['label'] == -1]
    return auroc(pos, neg), auprc(pos, neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--solved', required=True)
    ap.add_argument('--css', required=True)
    ap.add_argument('--ptrue', required=True)
    ap.add_argument('--cfq', required=True)
    ap.add_argument('--max-steps', type=int, default=40, help='drop longer chains, as for Qwen/MATH-L5')
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()

    recs = [r for r in json.load(open(a.solved, encoding='utf-8')) if r.get('status') == 'ok']
    long_ = [r['id'] for r in recs if len(r['steps']) > a.max_steps]
    recs = [r for r in recs if len(r['steps']) <= a.max_steps]
    for r in recs:
        if 'answer_correct' not in r:
            raise SystemExit('%s has no answer_correct field' % r['id'])
        r['label'] = -1 if r['answer_correct'] else NOT_A_STEP
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8')
    json.dump(recs, tmp)
    tmp.close()
    try:
        ch, missing, _ = E.load(tmp.name, a.css, None, None, None, a.ptrue, a.cfq)
    finally:
        os.unlink(tmp.name)
    nw = sum(c['label'] != -1 for c in ch)
    if nw == 0 or nw == len(ch):
        raise SystemExit('need both wrong and right chains: %d wrong of %d' % (nw, len(ch)))
    print('%d chains (%d with a wrong answer, %d right); %d longer than %d steps dropped; %d not finished in every stage'
          % (len(ch), nw, len(ch) - nw, len(long_), a.max_steps, len(missing)))

    fz = json.load(open(os.path.join(ROOT, 'results/dev/css_frozen_llama31-8b.json'), encoding='utf-8'))
    t_r, p_r, t_p = fz[RCSA]['t'], fz[RCSA]['param'], fz[PTRUE]['t']
    print('frozen Llama setting: R-CSA param (w, lam, m, kappa) = %s, t = %.4f; P(TRUE) t = %.4f' % (p_r, t_r, t_p))

    sR, sP = chain_scores(ch, E.s_css_full, p_r), chain_scores(ch, E.s_ptrue_full, None)
    allidx = list(range(len(ch)))
    (aR, prR), (aP, prP) = ranking(ch, sR, allidx), ranking(ch, sP, allidx)
    wrong = [k for k, c in enumerate(ch) if c['label'] != -1]
    cor = [k for k, c in enumerate(ch) if c['label'] == -1]
    rng = random.Random(42)
    dA, dP = [], []
    for _ in range(a.boot):
        smp = [rng.choice(wrong) for _ in wrong] + [rng.choice(cor) for _ in cor]
        (x1, y1), (x2, y2) = ranking(ch, sR, smp), ranking(ch, sP, smp)
        dA.append(x1 - x2)
        dP.append(y1 - y2)
    ci = lambda d: (sorted(d)[int(0.025 * len(d))], sorted(d)[int(0.975 * len(d)) - 1])
    lo, hi = ci(dA)
    lo2, hi2 = ci(dP)
    print('\nNo threshold')
    print('  chain AUROC  R-CSA %.3f  P(TRUE) %.3f  diff %+.3f [%+.3f, %+.3f]%s'
          % (aR, aP, aR - aP, lo, hi, ' *' if lo > 0 or hi < 0 else ''))
    print('  AUPRC        R-CSA %.3f  P(TRUE) %.3f  diff %+.3f [%+.3f, %+.3f]%s   (base rate %.2f)'
          % (prR, prP, prR - prP, lo2, hi2, ' *' if lo2 > 0 or hi2 < 0 else '', nw / len(ch)))

    print('\nAt the frozen Llama thresholds (nothing tuned on these chains)')
    print('  %-10s %-14s %5s %5s %5s %5s %5s' % ('method', 'TP/FN/FP/TN', 'prec', 'rec', 'spec', 'F1', 'bal'))
    for name, fn, t, p in (('R-CSA', E.s_css_full, t_r, p_r), ('P(TRUE)', E.s_ptrue_full, t_p, None)):
        st = F.stats(ch, E.preds_for(ch, 'css', fn, t, p))
        fp = st['n_cor'] - st['clean']
        print('  %-10s %3d/%3d/%3d/%3d %5.2f %5.2f %5.2f %5.2f %5.2f'
              % (name, st['flagged_wrong'], nw - st['flagged_wrong'], fp, st['clean'], st['prec'] or 0.0,
                 st['rec'], st['spec'], st['f1'], (st['rec'] + st['spec']) / 2))
    prec_all = nw / len(ch)
    print('  %-10s %3d/%3d/%3d/%3d %5.2f %5.2f %5.2f %5.2f %5.2f'
          % ('flag all', nw, 0, len(ch) - nw, 0, prec_all, 1.0, 0.0, 2 * prec_all / (1 + prec_all), 0.5))


if __name__ == '__main__':
    main()
