import os, sys, json, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import css_eval as E
import final_table as F

R = '**R-CSA (ours)**'
SETS = [
    ('Mistral-7B / GSM8K', 'results/test/test_mistral7b', '_solved.json', 'mistral7b'),
    ('Qwen2.5-7B / MATH-L5', 'results/test/test_qwen25-7b_math5', '_le40_solved.json', 'qwen25-7b_math5'),
]


def chain_scores(ch, src, fn, param):
    out = {}
    for c in ch:
        v = [x for _, x in F.step_scores(c, src, fn, param) if x is not None]
        out[c['id']] = -min(v) if v else float('-inf')
    return out


def au(cs, s):
    return F.auroc([s[c['id']] for c in cs if c['label'] != -1], [s[c['id']] for c in cs if c['label'] == -1])


def boot_diff(ch, A, B, n=1000):
    wrong = [c for c in ch if c['label'] != -1]
    right = [c for c in ch if c['label'] == -1]
    rng = random.Random(42)
    d = sorted(au(cs, A) - au(cs, B) for cs in
               ([rng.choice(wrong) for _ in wrong] + [rng.choice(right) for _ in right] for _ in range(n)))
    lo, hi = d[int(0.025 * n)], d[int(0.975 * n) - 1]
    return '%+.3f [%+.3f, %+.3f]%s' % (au(ch, A) - au(ch, B), lo, hi, ' *' if lo > 0 or hi < 0 else '')


for name, T, lab, m in SETS:
    ch, missing, _ = E.load(T + lab, T + '_css.json', T + '_feng.json', T + '_critic.json', T + '_selfcheck.json',
                            T + '_ptrue_full.json', T + '_cfq.json')
    shared = json.load(open('results/dev/css_frozen_%s.json' % m, encoding='utf-8'))
    perm = json.load(open('results/dev/css_frozen_%s_permodel.json' % m, encoding='utf-8'))
    for k in ('Feng (2025)', 'P(TRUE) alone (baseline)'):
        if shared[k] != perm[k]:
            raise SystemExit('%s: %s setting differs between the two frozen files' % (m, k))
    print('=' * 20, '%s: %d chains (%d wrong), %d left out'
          % (name, len(ch), sum(c['label'] != -1 for c in ch), len(missing)))
    pt = chain_scores(ch, 'css', E.s_ptrue_full, None)
    fg = chain_scores(ch, 'feng', E.s_feng, shared['Feng (2025)']['param'])
    print('  P(TRUE) alone   chain AUROC %.3f' % au(ch, pt))
    print('  Feng (2025)     chain AUROC %.3f' % au(ch, fg))
    for label, cfg in (('shared (Llama weights)', shared), ('per-model', perm)):
        p = cfg[R]['param']
        rc = chain_scores(ch, 'css', E.s_css_full, p)
        print('  R-CSA %-22s (w, lam, m, kappa) = %s, t = %.4f' % (label, tuple(p), cfg[R]['t']))
        print('    chain AUROC %.3f | vs P(TRUE) %s | vs Feng %s'
              % (au(ch, rc), boot_diff(ch, rc, pt), boot_diff(ch, rc, fg)))
