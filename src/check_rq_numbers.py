import os, sys, json, random, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import css_eval as E
import final_table as F
import check_counterfactual_split as S

rd = lambda p: json.load(open(p, encoding='utf-8'))
wF = rd('results/dev/css_frozen_llama31-8b.json')['Feng (2025)']['param']
sens = lambda r: E.delta(r, 'logodds') if r.get('alts') and r.get('p') is not None else 0.0


def chain_s(ch, src, fn):
    out = {}
    for c in ch:
        v = [x for _, x in F.step_scores(c, src, fn, None) if x is not None]
        out[c['id']] = -min(v) if v else float('-inf')
    return out


def step_s(ch, src, fn):
    pos, neg = {}, {}
    for c in ch:
        for k, x in F.step_scores(c, src, fn, None):
            if x is None or (c['label'] != -1 and k > c['label']):
                continue
            (pos if k == c['label'] else neg)[(c['id'], k)] = -x
    return pos, neg


def boot_diff(ch, A, B, step=False, n=1000):
    wrong = [c for c in ch if c['label'] != -1]
    right = [c for c in ch if c['label'] == -1]
    if step:
        def per_chain(P, N):
            out = {c['id']: ([], []) for c in ch}
            for (i, _), v in P.items():
                out[i][0].append(v)
            for (i, _), v in N.items():
                out[i][1].append(v)
            return out
        common = lambda X, Y: {k: v for k, v in X.items() if k in Y}
        ga = per_chain(common(A[0], B[0]), common(A[1], B[1]))
        gb = per_chain(common(B[0], A[0]), common(B[1], A[1]))

        def m(cs, g):
            return S.auroc([v for c in cs for v in g[c['id']][0]], [v for c in cs for v in g[c['id']][1]])
        f = lambda cs: m(cs, ga) - m(cs, gb)
    else:
        f = lambda cs: (S.auroc([A[c['id']] for c in cs if c['label'] != -1], [A[c['id']] for c in cs if c['label'] == -1])
                        - S.auroc([B[c['id']] for c in cs if c['label'] != -1], [B[c['id']] for c in cs if c['label'] == -1]))
    full = f(ch)
    rng = random.Random(42)
    d = sorted(f([rng.choice(wrong) for _ in wrong] + [rng.choice(right) for _ in right]) for _ in range(n))
    lo, hi = d[int(0.025 * n)], d[int(0.975 * n) - 1]
    return '%+.3f [%+.3f, %+.3f]%s' % (full, lo, hi, ' *' if lo > 0 or hi < 0 else '')


def au_chain(ch, s):
    return S.auroc([s[c['id']] for c in ch if c['label'] != -1], [s[c['id']] for c in ch if c['label'] == -1])


def au_step(P):
    return S.auroc(list(P[0].values()), list(P[1].values()))


def attach_stated(ch, path):
    conf = {r['id']: r for r in rd(path) if r.get('status') == 'ok'}
    ch = [c for c in ch if c['id'] in conf and len(conf[c['id']]['steps']) == c['n_steps']]
    for c in ch:
        for i, r in c['css'].items():
            v = conf[c['id']]['steps'][i]['conf']
            r['V'] = E.lg(v) if v is not None else None
    return ch


print('=' * 20, '1. R-CSA vs Feng (2025), chain AUROC, first-error-label chain sets')
SET = [
    ('Llama-3.1-8B / GSM8K-Platinum test', 'results/test/test_llama31-8b_solved.json', 'results/test/test_llama31-8b', 'cfq', None, 2.0),
    ('Mistral-7B / GSM8K-Platinum test', 'results/test/test_mistral7b_solved.json', 'results/test/test_mistral7b', 'cfq', None, 2.0),
    ('Qwen2.5-7B / MATH-L5 test', 'results/test/test_qwen25-7b_math5_le40_solved.json', 'results/test/test_qwen25-7b_math5', 'cfq',
     'results/test/test_qwen25-7b_math5_critic.json', 2.0),
    ('Llama-3.1-8B / StrategyQA dev', 'data/dev/dev_llama31-8b_sqa2_solved.json', 'results/dev/dev_llama31-8b_sqa', None, None, 0.0),
    ('Mistral-7B / StrategyQA dev', 'data/dev/dev_mistral7b_sqa2_solved.json', 'results/dev/dev_mistral7b_sqa', None, None, 0.0),
    ('Qwen2.5-7B / StrategyQA dev', 'data/dev/dev_qwen25-7b_sqa2_solved.json', 'results/dev/dev_qwen25-7b_sqa', None, None, 0.0),
    ('Llama-3.1-8B / TruthfulQA dev, judge alone', 'data/dev/dev_llama31-8b_tqa_solved.json', 'results/dev/dev_llama31-8b_tqa', None, '_alone', 0.0),
    ('Llama-3.1-8B / TruthfulQA dev, judge with context', 'data/dev/dev_llama31-8b_tqa_solved.json', 'results/dev/dev_llama31-8b_tqa', None, '', 0.0),
]
for name, lab, pre, cfq, extra, kappa in SET:
    tqa = extra in ('_alone', '')
    suf = extra if tqa else ''
    if not os.path.exists(lab):
        print(name, 'NO LABELS', lab); continue
    try:
        ch, miss, _ = E.load(lab, pre + '_css%s.json' % suf, pre + '_feng.json',
                             extra if (extra and not tqa) else None, None, pre + '_ptrue_full%s.json' % suf,
                             pre + '_cfq.json' if cfq else None)
    except SystemExit as e:
        print(name, 'LOAD FAILED', str(e)[:200]); continue
    nw = sum(c['label'] != -1 for c in ch)
    r = chain_s(ch, 'css', lambda r, _: E.s_css_full(r, (1.0, 1.0, 0.0, kappa)))
    f = chain_s(ch, 'feng', lambda r, _: E.s_feng(r, wF))
    print('  %-50s n=%d (%d wrong) R-CSA %.3f  Feng %.3f  diff %s' % (name, len(ch), nw, au_chain(ch, r), au_chain(ch, f),
                                                                     boot_diff(ch, r, f)))

print('=' * 20, '2. Conf = stated confidence vs Conf = P(TRUE), and what Sens adds to stated confidence (text, dev)')
for name, lab, pre, suf, stated in [
        ('Llama / StrategyQA dev', 'data/dev/dev_llama31-8b_sqa2_solved.json', 'results/dev/dev_llama31-8b_sqa', '', 'results/dev/dev_llama31-8b_sqa_stated_conf.json'),
        ('Llama / TruthfulQA dev, judge alone', 'data/dev/dev_llama31-8b_tqa_solved.json', 'results/dev/dev_llama31-8b_tqa', '_alone', 'results/dev/dev_llama31-8b_tqa_stated_conf.json')]:
    ch, _, _ = E.load(lab, pre + '_css%s.json' % suf, None, None, None, pre + '_ptrue_full%s.json' % suf, None)
    ch = attach_stated(ch, stated)
    fP = lambda r, _: E.s_css_full(r, (1.0, 1.0, 0.0, 0.0))
    fS = lambda r, _: None if r.get('V') is None else r['V'] + sens(r) + 0.5
    fS0 = lambda r, _: r.get('V')
    cP, cS, cS0 = chain_s(ch, 'css', fP), chain_s(ch, 'css', fS), chain_s(ch, 'css', fS0)
    sP, sS, sS0 = step_s(ch, 'css', fP), step_s(ch, 'css', fS), step_s(ch, 'css', fS0)
    print('  %s, n=%d' % (name, len(ch)))
    print('    chain AUROC: R-CSA P(TRUE) %.3f | R-CSA stated %.3f | stated alone %.3f' % (au_chain(ch, cP), au_chain(ch, cS), au_chain(ch, cS0)))
    print('    step AUROC : R-CSA P(TRUE) %.3f | R-CSA stated %.3f | stated alone %.3f' % (au_step(sP), au_step(sS), au_step(sS0)))
    print('    stated minus P(TRUE): chain %s | step %s' % (boot_diff(ch, cS, cP), boot_diff(ch, sS, sP, step=True)))
    print('    Sens added to stated: chain %s | step %s' % (boot_diff(ch, cS, cS0), boot_diff(ch, sS, sS0, step=True)))

print('=' * 20, '3. Mistral NeMo 12B / GSM8K-Platinum test (labels from answer correctness)')
recs = [r for r in rd('results/test/test_nemo12b_solved.json') if r.get('status') == 'ok']
for r in recs:
    r['label'] = -1 if r.get('answer_correct') else 10 ** 6
tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8'); json.dump(recs, tmp); tmp.close()
chains, skipped = S.build(tmp.name, 'results/test/test_nemo12b', None)
nw = sum(c['label'] != -1 for c in chains)
print('  counterfactual split: %d chains (%d wrong), skipped %d' % (len(chains), nw, skipped))
pre = {r[0]: S.precompute(chains, r[1]) for r in S.ROWS}
for rn, _ in S.ROWS:
    m = S.measures(pre[rn], range(len(chains)))
    print('    %-46s chain AUROC %.3f  AUPRC %.3f' % (rn, m['chain AUROC'], m['AUPRC']))
wrong = [k for k, c in enumerate(chains) if c['label'] != -1]; cor = [k for k, c in enumerate(chains) if c['label'] == -1]
rng = random.Random(42)
smp = [[rng.choice(wrong) for _ in wrong] + [rng.choice(cor) for _ in cor] for _ in range(1000)]
for tn, a, b in S.TESTS:
    out = []
    for k in ('chain AUROC', 'AUPRC'):
        pa, pb = pre[S.ROWS[a][0]], pre[S.ROWS[b][0]]
        full = S.measures(pa, range(len(chains)))[k] - S.measures(pb, range(len(chains)))[k]
        d = sorted(S.measures(pa, s)[k] - S.measures(pb, s)[k] for s in smp)
        lo, hi = d[25], d[974]
        out.append('%+.3f [%+.3f, %+.3f]%s' % (full, lo, hi, ' *' if lo > 0 or hi < 0 else ''))
    print('    %-50s chain AUROC %s | AUPRC %s' % (tn, out[0], out[1]))
ch, _, _ = E.load(tmp.name, 'results/test/test_nemo12b_css.json', None, None, None, 'results/test/test_nemo12b_ptrue_full.json',
                  'results/test/test_nemo12b_cfq.json')
for c in ch:
    if c['label'] != -1:
        c['label'] = 10 ** 6
ch = attach_stated(ch, 'results/test/test_nemo12b_stated_conf.json')
rest = lambda r: E.agreement(r) - 2.0 * (1.0 - r['cfq'] if r.get('cfq') is not None else 0.0)
cP = chain_s(ch, 'css', lambda r, _: E.s_css_full(r, (1.0, 1.0, 0.0, 2.0)))
cS = chain_s(ch, 'css', lambda r, _: None if r.get('V') is None else r['V'] + sens(r) + rest(r))
print('  exploratory (two-sided), stated minus P(TRUE), n=%d: chain AUROC %.3f vs %.3f, diff %s'
      % (len(ch), au_chain(ch, cS), au_chain(ch, cP), boot_diff(ch, cS, cP)))
os.unlink(tmp.name)

print('=' * 20, '4. Stated-confidence values')
for p in ['results/test/test_nemo12b_stated_conf.json', 'results/dev/dev_llama31-8b_sqa_stated_conf.json',
          'results/dev/dev_llama31-8b_tqa_stated_conf.json']:
    v = [s['conf'] for r in rd(p) if r.get('status') == 'ok' for s in r['steps']]
    g = [x for x in v if x is not None]
    print('  %-50s steps %d unparsed %d | share 1.0 %.0f%% | share 0.0 %.0f%% | distinct %d'
          % (os.path.basename(p), len(v), len(v) - len(g), 100 * sum(x == 1.0 for x in g) / len(g),
             100 * sum(x == 0.0 for x in g) / len(g), len(set(g))))
for p in ['results/test/test_llama31-8b_feng.json', 'results/test/test_mistral7b_feng.json',
          'results/test/test_qwen25-7b_math5_feng.json', 'results/test/test_nemo12b_feng.json']:
    v = [st['conf'] for r in rd(p) if r.get('status') == 'ok' for s in r['steps'] for st in s.get('statements', [])
         if st.get('conf') is not None]
    print('  Feng verbal conf, %-38s statements %d | share 0.0 %.0f%% | share 1.0 %.0f%%'
          % (os.path.basename(p), len(v), 100 * sum(x == 0.0 for x in v) / len(v), 100 * sum(x == 1.0 for x in v) / len(v)))

print('=' * 20, '5. P(TRUE) saturation (>= 0.999), all steps')
for p in ['results/test/test_llama31-8b_ptrue_full.json', 'results/test/test_mistral7b_ptrue_full.json',
          'results/test/test_qwen25-7b_math5_ptrue_full.json', 'results/test/test_nemo12b_ptrue_full.json',
          'results/dev/dev_llama31-8b_tqa_ptrue_full_alone.json', 'results/dev/dev_llama31-8b_sqa_ptrue_full.json']:
    v = [s['p_full'] for r in rd(p) if r.get('status') == 'ok' for s in r['steps'] if s.get('p_full') is not None]
    print('  %-50s steps %d | >= 0.999: %.0f%%' % (os.path.basename(p), len(v), 100 * sum(x >= 0.999 for x in v) / len(v)))
