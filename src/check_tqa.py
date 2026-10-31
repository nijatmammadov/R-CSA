import os
import sys
import json
import math
import random
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TYPES = ['factual', 'temporal', 'quantitative', 'logical', 'causal']


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def build(labels_path, css_path, pt_path):
    labels = {r['id']: r for r in load_json(labels_path)}
    css = {r['id']: r for r in load_json(css_path) if r.get('status') == 'ok'}
    pt = {r['id']: r for r in load_json(pt_path) if r.get('status') == 'ok'}
    chains, problems = [], []
    for i, lab in labels.items():
        if lab.get('status') != 'ok' or lab.get('label') is None:
            continue
        if i not in css or i not in pt:
            problems.append('%s: missing in %s' % (i, 'css' if i not in css else 'ptrue'))
            continue
        n = len(lab['steps'])
        if len(css[i]['steps']) != n or len(pt[i]['steps']) != n:
            problems.append('%s: step count differs (labels %d, css %d, ptrue %d)'
                            % (i, n, len(css[i]['steps']), len(pt[i]['steps'])))
            continue
        steps = []
        for k in range(n):
            c = css[i]['steps'][k]
            q = pt[i]['steps'][k]
            if c['i'] != k or q['i'] != k:
                problems.append('%s: step index out of order at %d' % (i, k))
            if c.get('regen'):
                problems.append('%s step %d: has re-derivations (not expected)' % (i, k))
            steps.append({'conf': q['p_full'], 'p': c['p'],
                          'probes': [(a['type'], a['p']) for a in c['alts'] if a.get('p') is not None]})
        chains.append({'id': i, 'label': lab['label'], 'steps': steps})
    return chains, problems


def make_score(drop_type=None, use_sens=True, use_conf=True):
    def score(st):
        if st['conf'] is None:
            return None
        s = 0.5
        if use_conf:
            s += logit(st['conf'])
        if use_sens and st['p'] is not None:
            ps = [p for t, p in st['probes'] if t != drop_type]
            if ps:
                s += logit(st['p']) - sum(logit(p) for p in ps) / len(ps)
        return s
    return score


VARIANTS = [('R-CSA (all parts)', make_score())] + \
           [('without %s probes' % t, make_score(drop_type=t)) for t in TYPES] + \
           [('without step sensitivity', make_score(use_sens=False)),
            ('without Conf (2c)', make_score(use_conf=False))]


def scores_of(chains, fn):
    return {c['id']: [fn(st) for st in c['steps']] for c in chains}


def predict(vals, t):
    for k, v in enumerate(vals):
        if v is not None and v <= t:
            return k
    return -1


def counts(chains, pred):
    tp = fn_ = fp = tn = exact = 0
    for c in chains:
        p = pred[c['id']]
        if c['label'] != -1:
            if p != -1:
                tp += 1
            else:
                fn_ += 1
            exact += p == c['label']
        else:
            if p != -1:
                fp += 1
            else:
                tn += 1
    return tp, fn_, fp, tn, exact


def metrics(chains, pred):
    tp, fn_, fp, tn, exact = counts(chains, pred)
    nw, nc = tp + fn_, fp + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / nw if nw else 0.0
    spec = tn / nc if nc else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    ex = exact / nw if nw else 0.0
    pb = 2 * ex * spec / (ex + spec) if ex + spec else 0.0
    return {'tp': tp, 'fn': fn_, 'fp': fp, 'tn': tn, 'exact': exact, 'prec': prec, 'rec': rec,
            'spec': spec, 'f1': f1, 'pbf1': pb}


def auroc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rsum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        rsum += (i + j + 1) / 2 * sum(x[1] for x in allv[i:j])
        i = j
    return (rsum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def chain_auroc(chains, sc):
    def low(i):
        v = [x for x in sc[i] if x is not None]
        return min(v) if v else float('inf')
    return auroc([-low(c['id']) for c in chains if c['label'] != -1],
                 [-low(c['id']) for c in chains if c['label'] == -1])


def step_auroc(chains, sc):
    pos, neg = [], []
    for c in chains:
        for k, v in enumerate(sc[c['id']]):
            if v is None or (c['label'] != -1 and k > c['label']):
                continue
            (pos if k == c['label'] else neg).append(-v)
    return auroc(pos, neg)


def candidates(chains, sc):
    v = sorted({x for c in chains for x in sc[c['id']] if x is not None})
    if not v:
        return [float('-inf')]
    k = min(60, len(v))
    return [float('-inf')] + [v[int(i * (len(v) - 1) / max(1, k - 1))] for i in range(k)]


def tune(chains, sc, min_recall=0.8):
    best = None
    for t in candidates(chains, sc):
        m = metrics(chains, {c['id']: predict(sc[c['id']], t) for c in chains})
        if m['tp'] < min_recall * (m['tp'] + m['fn']) - 1e-9:
            continue
        key = (-m['fp'], m['exact'])
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def folds(chains, k=5, seed=42):
    wrong = sorted(c['id'] for c in chains if c['label'] != -1)
    clean = sorted(c['id'] for c in chains if c['label'] == -1)
    rng = random.Random(seed)
    rng.shuffle(wrong)
    rng.shuffle(clean)
    f = {i: j % k for j, i in enumerate(wrong)}
    f.update({i: j % k for j, i in enumerate(clean)})
    return f


def cv_predict(chains, sc, k=5):
    fold = folds(chains, k)
    pred, ts = {}, []
    for f in range(k):
        train = [c for c in chains if fold[c['id']] != f]
        t = tune(train, sc)
        ts.append(t)
        for c in chains:
            if fold[c['id']] == f:
                pred[c['id']] = predict(sc[c['id']], t)
    return pred, ts


def boot_diff(chains, sc_a, pred_a, sc_b, pred_b, n=1000, seed=42):
    wrong = [c for c in chains if c['label'] != -1]
    clean = [c for c in chains if c['label'] == -1]
    rng = random.Random(seed)

    def all_measures(ch, sc, pred):
        m = metrics(ch, pred)
        return {'step_auroc': step_auroc(ch, sc), 'chain_auroc': chain_auroc(ch, sc),
                'spec': m['spec'], 'pbf1': m['pbf1']}
    keys = ['step_auroc', 'chain_auroc', 'spec', 'pbf1']
    a0, b0 = all_measures(chains, sc_a, pred_a), all_measures(chains, sc_b, pred_b)
    d = {k: [] for k in keys}
    for _ in range(n):
        smp = [rng.choice(wrong) for _ in wrong] + [rng.choice(clean) for _ in clean]
        ren = [dict(c, id='%s#%d' % (c['id'], j)) for j, c in enumerate(smp)]
        sa = {r['id']: sc_a[c['id']] for r, c in zip(ren, smp)}
        sb = {r['id']: sc_b[c['id']] for r, c in zip(ren, smp)}
        pa = {r['id']: pred_a[c['id']] for r, c in zip(ren, smp)}
        pb = {r['id']: pred_b[c['id']] for r, c in zip(ren, smp)}
        x, y = all_measures(ren, sa, pa), all_measures(ren, sb, pb)
        for k in keys:
            d[k].append(x[k] - y[k])
    out = {}
    for k in keys:
        v = sorted(d[k])
        out[k] = (a0[k] - b0[k], v[int(0.025 * n)], v[int(0.975 * n) - 1])
    return out


def fmt_ci(x):
    d, lo, hi = x
    mark = ' *' if lo > 0 or hi < 0 else ''
    return '%+.3f [%+.3f, %+.3f]%s' % (d, lo, hi, mark)


def section_inputs(paths, chains, problems):
    print('== A. Inputs')
    for name, p in paths.items():
        print('  %-14s %s' % (name, os.path.relpath(p, ROOT)))
    css = load_json(paths['css'])
    pt = load_json(paths['ptrue'])
    print('  css config   :', {k: v for k, v in css[0]['config'].items() if k != 'probe_types'})
    print('  ptrue config :', pt[0]['config'])
    nw = sum(c['label'] != -1 for c in chains)
    pos = {}
    for c in chains:
        if c['label'] != -1:
            k = c['label'] if c['label'] < 5 else '5+'
            pos[k] = pos.get(k, 0) + 1
    print('  chains used  : %d (%d with a wrong step, %d clean)' % (len(chains), nw, len(chains) - nw))
    print('  first-error step positions:', dict(sorted(pos.items(), key=lambda x: str(x[0]))))
    nst = sum(len(c['steps']) for c in chains)
    by = {}
    for c in chains:
        for st in c['steps']:
            for t, _ in st['probes']:
                by[t] = by.get(t, 0) + 1
    print('  steps: %d | steps without a claim judgement: %d | steps without any probe: %d'
          % (nst, sum(st['p'] is None for c in chains for st in c['steps']),
             sum(not st['probes'] for c in chains for st in c['steps'])))
    print('  probes by type:', by)
    print('  problems: %s' % (problems if problems else 'none'))


def section_example(chains, ex_id):
    c = next((c for c in chains if c['id'] == ex_id), None)
    if c is None:
        print('  (no chain %s)' % ex_id)
        return
    print('  %s, labelled first wrong step: %s' % (c['id'], c['label']))
    for k, st in enumerate(c['steps']):
        lp = logit(st['p'])
        pl = [logit(p) for _, p in st['probes']]
        sens = lp - sum(pl) / len(pl) if pl else 0.0
        s = sens + logit(st['conf']) + 0.5
        print('  step %d%s: P(TRUE)=%.4f logit %+.3f | claim P(A)=%.4f logit %+.3f | probes: %s'
              % (k, '  <- labelled' if k == c['label'] else '', st['conf'], logit(st['conf']), st['p'], lp,
                 ', '.join('%s %.4f (%+.2f)' % (t, p, logit(p)) for t, p in st['probes']) or 'none'))
        print('          Sens = %+.3f - mean(%s) = %+.3f | S = Sens + Conf + 0.5 = %+.3f'
              % (lp, ', '.join('%+.2f' % x for x in pl) or '-', sens, s))


def run_mode(name, chains, ex_id, crosscheck_paths, n_boot):
    print('\n== B. Worked example (check by hand)')
    section_example(chains, ex_id)

    print('\n== C. Every variant, 5-fold CV (independent code)')
    print('  %-30s %-13s %5s %5s %5s %5s %5s %6s %7s %7s  thresholds per fold'
          % ('variant', 'TP/FN/FP/TN', 'prec', 'rec', 'spec', 'F1', 'PBF1', 'exact', 'chainAU', 'stepAU'))
    res = {}
    for vname, fn in VARIANTS:
        sc = scores_of(chains, fn)
        pred, ts = cv_predict(chains, sc)
        m = metrics(chains, pred)
        res[vname] = (sc, pred, m, chain_auroc(chains, sc), step_auroc(chains, sc))
        print('  %-30s %3d/%2d/%2d/%2d  %.3f %.3f %.3f %.3f %.3f %3d/%d %.4f  %.4f  %s'
              % (vname, m['tp'], m['fn'], m['fp'], m['tn'], m['prec'], m['rec'], m['spec'], m['f1'], m['pbf1'],
                 m['exact'], m['tp'] + m['fn'], res[vname][3], res[vname][4], ' '.join('%.2f' % t for t in ts)))
    rnd = []
    for seed in range(20):
        g = random.Random(seed)
        sc = {c['id']: [g.random() for _ in c['steps']] for c in chains}
        pred, _ = cv_predict(chains, sc)
        rnd.append((metrics(chains, pred), chain_auroc(chains, sc), step_auroc(chains, sc)))
    av = lambda k: sum(r[0][k] for r in rnd) / len(rnd)
    print('  %-30s %13s  %.3f %.3f %.3f %.3f %.3f %10s %.4f  %.4f   (mean of 20 seeds)'
          % ('reference: random score', '', av('prec'), av('rec'), av('spec'), av('f1'), av('pbf1'), '',
             sum(r[1] for r in rnd) / 20, sum(r[2] for r in rnd) / 20))
    m = metrics(chains, {c['id']: 0 for c in chains})
    print('  %-30s %3d/%2d/%2d/%2d  %.3f %.3f %.3f %.3f %.3f'
          % ('reference: flag every chain', m['tp'], m['fn'], m['fp'], m['tn'], m['prec'], m['rec'], m['spec'],
             m['f1'], m['pbf1']))

    print('\n== D. Variant minus full R-CSA, stratified bootstrap over chains (%d, seed 42); * = CI excludes 0' % n_boot)
    print('  %-30s %-28s %-28s %-28s %-28s' % ('removed', 'step AUROC', 'chain AUROC', 'specificity', 'PB F1'))
    full = res['R-CSA (all parts)']
    for vname, _ in VARIANTS[1:]:
        sc, pred = res[vname][0], res[vname][1]
        b = boot_diff(chains, sc, pred, full[0], full[1], n=n_boot)
        print('  %-30s %-28s %-28s %-28s %-28s' % (vname.replace('without ', ''), fmt_ci(b['step_auroc']),
              fmt_ci(b['chain_auroc']), fmt_ci(b['spec']), fmt_ci(b['pbf1'])))

    print('\n== E. Cross-check with the repo code (css_eval.py / final_table.py)')
    crosscheck(chains, res, crosscheck_paths)
    return res


def crosscheck(chains, res, paths):
    sys.path.insert(0, HERE)
    import css_eval as E
    import final_table as F
    rc, _, _ = E.load(paths['labels'], paths['css'], None, None, ptrue_full_path=paths['ptrue'])
    if {c['id'] for c in rc} != {c['id'] for c in chains}:
        print('  MISMATCH: the repo loader uses different chains')

    def repo_fn(drop_type=None, use_sens=True, use_conf=True):
        def f(row, _p=None):
            if not row or row.get('p_full') is None:
                return None
            r = dict(row, alts=[a for a in row.get('alts') or [] if a.get('type') != drop_type])
            s = E.agreement(r)
            if use_conf:
                s += E.s_ptrue_full(r)
            if use_sens and r.get('p') is not None:
                s += E.delta(r, 'logodds')
            return s
        return f
    fns = [('R-CSA (all parts)', None)] + [('without %s probes' % t, repo_fn(drop_type=t)) for t in TYPES] + \
          [('without step sensitivity', repo_fn(use_sens=False)), ('without Conf (2c)', repo_fn(use_conf=False))]
    bad = 0
    for vname, fn in fns:
        if fn is None:
            fn = lambda row, _p=None: E.s_css_full(row, (1.0, 1.0, 0.0, 0.0))
        pred = E.cv_preds(rc, 'css', fn, [None], 'recall:0.8', 5)
        s = F.stats(rc, pred)
        mine = res[vname]
        repo = ((s['flagged_wrong'], s['n_wrong'] - s['flagged_wrong'], s['n_cor'] - s['clean'], s['clean']),
                s['pbf1'], F.chain_auroc(rc, 'css', fn, None), F.step_auroc(rc, 'css', fn, None)[0])
        ours = ((mine[2]['tp'], mine[2]['fn'], mine[2]['fp'], mine[2]['tn']), mine[2]['pbf1'], mine[3], mine[4])
        same = repo[0] == ours[0] and all(abs(a - b) < 1e-9 for a, b in zip(repo[1:], ours[1:]))
        bad += not same
        print('  %-30s repo %s PBF1 %.4f chainAU %.4f stepAU %.4f | independent %s PBF1 %.4f chainAU %.4f stepAU %.4f  %s'
              % (vname, '/'.join(map(str, repo[0])), repo[1], repo[2], repo[3], '/'.join(map(str, ours[0])),
                 ours[1], ours[2], ours[3], 'same' if same else 'MISMATCH'))
    print('  -> %s' % ('all variants identical' if not bad else '%d MISMATCH(ES)' % bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default=os.path.join(ROOT, 'data/dev/dev_llama31-8b_tqa_solved.json'))
    ap.add_argument('--prefix', default=os.path.join(ROOT, 'results/dev/dev_llama31-8b_tqa_'))
    ap.add_argument('--example', default='tqa_0013')
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    modes = {}
    for mode, suf in (('JUDGE ALONE', '_alone'), ('JUDGE WITH CONTEXT', '')):
        paths = {'labels': a.labels, 'css': a.prefix + 'css%s.json' % suf, 'ptrue': a.prefix + 'ptrue_full%s.json' % suf}
        chains, problems = build(paths['labels'], paths['css'], paths['ptrue'])
        print('\n######## %s' % mode)
        section_inputs(paths, chains, problems)
        modes[mode] = (chains, run_mode(mode, chains, a.example, paths, a.boot))

    print('\n######## F. Judge alone minus judge with context, full R-CSA and P(TRUE) alone (same chains)')
    ca, ra = modes['JUDGE ALONE']
    cc, rc = modes['JUDGE WITH CONTEXT']
    if {c['id'] for c in ca} != {c['id'] for c in cc}:
        print('  the two settings use different chains; comparison skipped')
        return
    for vname, label in (('R-CSA (all parts)', 'R-CSA'), ('without step sensitivity', 'P(TRUE) alone (= R-CSA without step sensitivity)')):
        b = boot_diff(ca, ra[vname][0], ra[vname][1], rc[vname][0], rc[vname][1], n=a.boot)
        print('  %-50s step AUROC %s | chain AUROC %s | spec %s | PB F1 %s'
              % (label, fmt_ci(b['step_auroc']), fmt_ci(b['chain_auroc']), fmt_ci(b['spec']), fmt_ci(b['pbf1'])))


if __name__ == '__main__':
    main()
