import os
import sys
import json
import math
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SETTINGS = [
    ('Llama / GSM8K-Platinum test', 'results/test/test_llama31-8b_solved.json', 'results/test/test_llama31-8b', None),
    ('Mistral / GSM8K-Platinum test', 'results/test/test_mistral7b_solved.json', 'results/test/test_mistral7b', None),
    ('Qwen / MATH Level 5 test', 'results/test/test_qwen25-7b_math5_le40_solved.json', 'results/test/test_qwen25-7b_math5',
     'results/test/test_qwen25-7b_math5_critic.json'),
    ('Llama / TruthfulQA dev, judge alone', 'data/dev/dev_llama31-8b_tqa_solved.json', 'results/dev/dev_llama31-8b_tqa', '_alone'),
    ('Llama / TruthfulQA dev, judge with context', 'data/dev/dev_llama31-8b_tqa_solved.json', 'results/dev/dev_llama31-8b_tqa', ''),
]

ROWS = [
    ('1 P(TRUE) alone', lambda s: s['C']),
    ('2 judge on the step alone', lambda s: s['J']),
    ('3 two judges, no counterfactuals', lambda s: s['C'] + s['J']),
    ('4 two judges + step probes', lambda s: s['C'] + s['J'] - (s['Pbar'] if s['Pbar'] is not None else 0.0)),
    ('5 two judges + question probes + agreement', lambda s: s['C'] + s['J'] + s['a'] - 2 * s['F']),
    ('6 two judges + all counterfactual parts',
     lambda s: s['C'] + s['J'] - (s['Pbar'] if s['Pbar'] is not None else 0.0) + s['a'] - 2 * s['F']),
    ('7 R-CSA as frozen',
     lambda s: s['C'] + ((s['J'] - s['Pbar']) if s['Pbar'] is not None else 0.0) + s['a'] - 2 * s['F']),
    ('8 counterfactual parts only', lambda s: -(s['Pbar'] if s['Pbar'] is not None else 0.0) + s['a'] - 2 * s['F']),
    ('9 two judges + question probes', lambda s: s['C'] + s['J'] - 2 * s['F']),
    ('10 two judges + agreement', lambda s: s['C'] + s['J'] + s['a']),
]
TESTS = [('all counterfactual parts on top of two judges', 5, 2),
         ('step probes on top of two judges', 3, 2),
         ('question probes + agreement on top of two judges', 4, 2),
         ('question probes alone on top of two judges', 8, 2),
         ('agreement alone on top of two judges', 9, 2),
         ('R-CSA as frozen vs two judges', 6, 2),
         ('R-CSA as frozen vs P(TRUE) alone', 6, 0)]

PUBLISHED = {
    'Llama / GSM8K-Platinum test': {'chain AUROC': (0.771, 0.720), 'AUPRC': (0.449, 0.325), 'step AUROC': (0.769, 0.733)},
    'Mistral / GSM8K-Platinum test': {'chain AUROC': (0.741, 0.694), 'AUPRC': (0.706, 0.641), 'step AUROC': (0.722, 0.687)},
    'Qwen / MATH Level 5 test': {'chain AUROC': (0.749, 0.785), 'AUPRC': (0.714, 0.746), 'step AUROC': (0.731, 0.743)},
}


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def load_json(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return json.load(f)


def build(labels, prefix, extra):
    tqa = extra in ('_alone', '')
    suf = extra if tqa else ''
    lab = {r['id']: r for r in load_json(labels)}
    css = {r['id']: r for r in load_json(prefix + '_css%s.json' % suf) if r.get('status') == 'ok'}
    pt = {r['id']: r for r in load_json(prefix + '_ptrue_full%s.json' % suf) if r.get('status') == 'ok'}
    cfq = None if tqa else {r['id']: r for r in load_json(prefix + '_cfq.json') if r.get('status') == 'ok'}
    keep = None
    if extra and not tqa:
        keep = {r['id'] for r in load_json(extra) if r.get('status') == 'ok'}
    chains, skipped = [], 0
    for i, r in lab.items():
        if r.get('status') != 'ok' or r.get('label') is None:
            continue
        if i not in css or i not in pt or (cfq is not None and i not in cfq) or (keep is not None and i not in keep):
            skipped += 1
            continue
        n = len(r['steps'])
        if len(css[i]['steps']) != n or len(pt[i]['steps']) != n or (cfq is not None and len(cfq[i]['steps']) != n):
            skipped += 1
            continue
        steps = []
        for k in range(n):
            c = css[i]['steps'][k]
            ps = [x['p'] for x in c.get('alts') or [] if x.get('p') is not None]
            rg = c.get('regen') or []
            q = cfq[i]['steps'][k].get('cfq') if cfq is not None else None
            steps.append({'C': logit(pt[i]['steps'][k]['p_full']), 'J': logit(c['p']),
                          'Pbar': sum(logit(x) for x in ps) / len(ps) if ps else None,
                          'a': c.get('regen_agree', 0) / len(rg) if rg else 0.5,
                          'F': (1.0 - q) if q is not None else 0.0})
        chains.append({'id': i, 'label': r['label'], 'steps': steps})
    return chains, skipped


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


def auprc(pos, neg):
    if not pos:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg], reverse=True)
    tp = fp = 0
    ap, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        g = allv[i:j]
        dtp = sum(x[1] for x in g)
        tp += dtp
        fp += len(g) - dtp
        ap += dtp * tp / (tp + fp)
        i = j
    return ap / len(pos)


def precompute(chains, fn):
    out = []
    for c in chains:
        v = [fn(s) for s in c['steps']]
        steps = [(k == c['label'], -x) for k, x in enumerate(v) if not (c['label'] != -1 and k > c['label'])]
        out.append((c['label'] != -1, -min(v), steps))
    return out


def measures(pre, idx):
    cp = [pre[k][1] for k in idx if pre[k][0]]
    cn = [pre[k][1] for k in idx if not pre[k][0]]
    sp = [x for k in idx for e, x in pre[k][2] if e]
    sn = [x for k in idx for e, x in pre[k][2] if not e]
    return {'chain AUROC': auroc(cp, cn), 'AUPRC': auprc(cp, cn), 'step AUROC': auroc(sp, sn)}


KEYS = ['chain AUROC', 'AUPRC', 'step AUROC']


def crosscheck(name, labels, prefix, extra, chains, pre7):
    sys.path.insert(0, HERE)
    import css_eval as E
    import final_table as F
    tqa = extra in ('_alone', '')
    suf = extra if tqa else ''
    rc, _, _ = E.load(os.path.join(ROOT, labels), os.path.join(ROOT, prefix + '_css%s.json' % suf), None,
                      None if tqa else (os.path.join(ROOT, extra) if extra else None),
                      ptrue_full_path=os.path.join(ROOT, prefix + '_ptrue_full%s.json' % suf),
                      cfq_path=None if tqa else os.path.join(ROOT, prefix + '_cfq.json'))
    fn = lambda row, _p=None: E.s_css_full(row, (1.0, 1.0, 0.0, 0.0 if tqa else 2.0))
    repo = (F.chain_auroc(rc, 'css', fn, None), F.step_auroc(rc, 'css', fn, None)[0])
    ours = measures(pre7, range(len(pre7)))
    same = {c['id'] for c in rc} == {c['id'] for c in chains} and abs(repo[0] - ours['chain AUROC']) < 1e-9 \
        and abs(repo[1] - ours['step AUROC']) < 1e-9
    print('  cross-check, R-CSA with css_eval.s_css_full: chain AUROC %.4f, step AUROC %.4f -> %s'
          % (repo[0], repo[1], 'same' if same else 'MISMATCH'))


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    for name, labels, prefix, extra in SETTINGS:
        chains, skipped = build(labels, prefix, extra)
        nw = sum(c['label'] != -1 for c in chains)
        nst = sum(len(c['steps']) for c in chains)
        noprobe = sum(s['Pbar'] is None for c in chains for s in c['steps'])
        print('\n######## %s' % name)
        print('  chains %d (%d wrong, %d correct), skipped %d | steps %d, without step probes %d'
              % (len(chains), nw, len(chains) - nw, skipped, nst, noprobe))
        pre = {r[0]: precompute(chains, r[1]) for r in ROWS}
        print('\n  %-46s %11s %8s %10s' % ('score', 'chain AUROC', 'AUPRC', 'step AUROC'))
        for rname, _ in ROWS:
            m = measures(pre[rname], range(len(chains)))
            print('  %-46s %11.3f %8.3f %10.3f' % (rname, m['chain AUROC'], m['AUPRC'], m['step AUROC']))
        if name in PUBLISHED:
            p = PUBLISHED[name]
            print('  published (R-CSA / P(TRUE) alone): chain AUROC %.3f / %.3f, AUPRC %.3f / %.3f, step AUROC %.3f / %.3f'
                  % (p['chain AUROC'] + p['AUPRC'] + p['step AUROC']))
        crosscheck(name, labels, prefix, extra, chains, pre[ROWS[6][0]])

        wrong = [k for k, c in enumerate(chains) if c['label'] != -1]
        cor = [k for k, c in enumerate(chains) if c['label'] == -1]
        rng = random.Random(42)
        samples = [[rng.choice(wrong) for _ in wrong] + [rng.choice(cor) for _ in cor] for _ in range(n_boot)]
        print('\n  differences, stratified bootstrap (%d); * = 95%% CI excludes 0' % n_boot)
        print('  %-50s %-28s %-28s %-28s' % ('test', 'chain AUROC', 'AUPRC', 'step AUROC'))
        for tname, a, b in TESTS:
            pa, pb = pre[ROWS[a][0]], pre[ROWS[b][0]]
            full_a, full_b = measures(pa, range(len(chains))), measures(pb, range(len(chains)))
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
                cells.append('%+.3f [%+.3f, %+.3f]%s' % (full_a[k] - full_b[k], lo, hi, ' *' if lo > 0 or hi < 0 else ''))
            print('  %-50s %-28s %-28s %-28s' % ((tname,) + tuple(cells)))


if __name__ == '__main__':
    main()
