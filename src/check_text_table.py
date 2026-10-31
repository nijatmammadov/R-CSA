import os
import sys
import json
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import css_eval as E
import final_table as F


def exists(p):
    return p if p and os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--css', required=True)
    ap.add_argument('--ptrue', required=True)
    ap.add_argument('--stated', default=None, help='pb_stated_conf.py output (R-CSA, Conf = stated confidence)')
    ap.add_argument('--feng', default=None)
    ap.add_argument('--selfcheck', default=None)
    ap.add_argument('--critic', default=None)
    ap.add_argument('--frozen-weights', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                            'results/dev/css_frozen_llama31-8b.json'))
    a = ap.parse_args()
    feng, sc, cr, st = exists(a.feng), exists(a.selfcheck), exists(a.critic), exists(a.stated)
    for name, p in (('stated-confidence', a.stated), ('Feng', a.feng), ('SelfCheckGPT', a.selfcheck), ('critic', a.critic)):
        if p and not exists(p):
            print('(no %s file at %s: left out)' % (name, p))
    ch, missing, _ = E.load(a.labels, a.css, feng, cr, sc, a.ptrue, None)
    if st:
        conf = {r['id']: r for r in json.load(open(st, encoding='utf-8')) if r.get('status') == 'ok'}
        gone = [c['id'] for c in ch if c['id'] not in conf or len(conf[c['id']]['steps']) != c['n_steps']]
        if gone:
            missing = list(missing) + gone
            ch = [c for c in ch if c['id'] not in gone]
        for c in ch:
            for i, r in c['css'].items():
                v = conf[c['id']]['steps'][i]['conf']
                r['V'] = E.lg(v) if v is not None else None
    nw = sum(c['label'] != -1 for c in ch)
    wF = json.load(open(a.frozen_weights, encoding='utf-8'))['Feng (2025)']['param']
    print('%d chains (%d wrong, %d correct)%s' % (len(ch), nw, len(ch) - nw,
          '; %d labelled chains lack a finished run of every method and are left out' % len(missing) if missing else ''))
    sens = lambda r: E.delta(r, 'logodds') if r.get('alts') and r.get('p') is not None else 0.0

    det, loc = [], []
    if sc:
        det.append(('SelfCheckGPT', 'selfcheck', E.s_selfcheck))
    if feng:
        det += [('Simple Confidence (stated)', 'feng', lambda r, _: E.s_simple(r)),
                ('Feng (2025)', 'feng', lambda r, _: E.s_feng(r, wF))]
    loc += [('P(TRUE) alone', 'css', lambda r, _: E.s_ptrue_full(r)),
            ('R-CSA, Conf = P(TRUE) (frozen)', 'css', lambda r, _: E.s_css_full(r, (1.0, 1.0, 0.0, 0.0)))]
    if st:
        loc.append(('R-CSA, Conf = stated confidence', 'css',
                    lambda r, _: None if r.get('V') is None else r['V'] + sens(r) + 0.5))

    rnd = []
    for seed in range(20):
        g = random.Random(seed)
        for c in ch:
            for r in c['css'].values():
                r['_r'] = g.random()
        fn = lambda r, _: r['_r']
        s = F.stats(ch, E.cv_preds(ch, 'css', fn, [None], 'recall:0.8', 5))
        rnd.append((F.chain_auroc(ch, 'css', fn, None), F.step_auroc(ch, 'css', fn, None)[0], s['pbf1'], s['exact'], s['spec']))
    rv = [sum(x[k] for x in rnd) / len(rnd) for k in range(5)]

    print('\nDetection: chain AUROC')
    for n, src, fn in det + loc:
        print('  %-34s %.3f' % (n, F.chain_auroc(ch, src, fn, None)))
    print('  %-34s %.3f' % ('random score (20 seeds)', rv[0]))

    print('\nLocalization: step AUROC | 5-fold CV threshold: PB F1, exact first errors, specificity')
    for n, src, fn in loc:
        s = F.stats(ch, E.cv_preds(ch, src, fn, [None], 'recall:0.8', 5))
        print('  %-34s %.3f | PB F1 %.2f  exact %3d/%d  spec %.2f'
              % (n, F.step_auroc(ch, src, fn, None)[0], s['pbf1'], s['exact'], nw, s['spec']))
    if cr:
        s = F.stats(ch, {c['id']: c['critic'] for c in ch})
        print('  %-34s   —   | PB F1 %.2f  exact %3d/%d  spec %.2f' % ('ProcessBench critic', s['pbf1'], s['exact'], nw, s['spec']))
    print('  %-34s %.3f | PB F1 %.2f  exact %3.0f/%d  spec %.2f' % ('random score (20 seeds)', rv[1], rv[2], rv[3], nw, rv[4]))


if __name__ == '__main__':
    main()
