import os
import sys
import json
import time
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb_common as pc
import final_table as F
from probe_filter import is_copy, is_vacuous
from css import CSS, Failed
from css_eval import load, lg, s_css_full, tune, preds_for

NEW_SLOTS = ['operation', 'operand', 'calculation', 'dependency', 'reading']
OLD_TO_NEW = {'logical': 'operation', 'factual': 'operand', 'temporal': 'operand',
              'quantitative': 'calculation', 'causal': 'dependency', 'reading': 'reading', 'mixed': 'mixed'}
FROZEN = [1.0, 1.0, 0.0, 2.0]
FROZEN_T = -2.634610435732803


def parse(raw):
    o = pc.xjson(raw)
    if isinstance(o, dict) and any(isinstance(o.get(t), str) for t in NEW_SLOTS):
        return {t: (o.get(t) if isinstance(o.get(t), str) else 'NONE') for t in NEW_SLOTS}
    return None


def ask_probes(asker, prompt, problem, steps, k):
    prior = ''.join('  %d. %s\n' % (j, s) for j, s in enumerate(steps[:k], 1)).rstrip() or '(none)'
    user = prompt.replace('<<QUESTION>>', problem).replace('<<PRIOR>>', prior).replace('<<STEP>>', steps[k])
    raw = ''
    for temp in (0.0, 0.3, 0.3):
        raw = asker.ask(None, user, max_tokens=1200, temperature=temp)
        o = parse(raw)
        if o:
            return o, None
    return {t: 'NONE' for t in NEW_SLOTS}, (raw or '')[:1500]


def run_chain(rec, asker, css, prompt, inner):
    out = json.loads(json.dumps(rec))
    steps = [s['text'] for s in rec['steps']]
    time_values = sorted(pc.time_numbers(rec['problem']))
    todo = [k for k, s in enumerate(rec['steps']) if s.get('shortened')]
    with ThreadPoolExecutor(max_workers=inner) as ex:
        got = dict(zip(todo, ex.map(lambda k: ask_probes(asker, prompt, rec['problem'], steps, k), todo)))
    jobs = []
    for k, row in enumerate(out['steps']):
        old_regen = [a for a in row.get('alts', []) if a.get('source') == 'regen']
        row['alts'] = old_regen
        row['dropped_old'] = row.pop('dropped', {})
        row['dropped'] = {}
        if k not in got:
            continue
        o, failed = got[k]
        if failed is not None:
            row['no_alternatives'] = failed
        txt, v0 = row['text'], pc.step_result(row['text'])
        prior_values = [pc.step_result(x) for x in steps[:k]]
        seen = {round(pc.step_result(a['text']), 6) if pc.step_result(a['text']) is not None else a['text']
                for a in old_regen}
        for slot in NEW_SLOTS:
            p = ' '.join((o.get(slot) or '').split())
            if not p or p.upper() == 'NONE':
                continue
            v = pc.step_result(p)
            why = None
            if p == txt or is_copy(txt, p) or is_vacuous(txt, p) or pc.not_an_alternative(txt, p):
                why = 'same claim'
            elif pc.arithmetic_ok(p) is False:
                why = 'own arithmetic wrong'
            elif v is not None and round(v, 6) in seen:
                why = 'duplicate value'
            if why:
                row['dropped'][why] = row['dropped'].get(why, 0) + 1
                continue
            seen.add(round(v, 6) if v is not None else p)
            row['alts'].append({'text': p, 'source': 'edit', 'slot': slot,
                                'type': pc.alternative_type(txt, p, prior_values, time_values) or 'mixed', 'p': None})
            jobs.append((k, len(row['alts']) - 1, p))

    def judge(job):
        k, j, p = job
        try:
            return job, css.judge(rec['problem'], steps[:k], p)
        except (Failed, pc.NoLogprobs):
            return job, None
    with ThreadPoolExecutor(max_workers=inner) as ex:
        for (k, j, _), v in ex.map(judge, jobs):
            out['steps'][k]['alts'][j]['p'] = v
    for row in out['steps']:
        row['alts'] = [a for a in row['alts'] if a.get('p') is not None]
    out['status'] = 'ok'
    return out


def cmd_run(a):
    pin, pout = ([float(x) for x in a.price.split(',')] if a.price else (None, None))
    if a.budget is not None and pin is None:
        raise SystemExit('--budget needs --price')
    old = [r for r in json.load(open(a.old, encoding='utf-8')) if r.get('status') == 'ok']
    if a.limit:
        old = old[:a.limit]
    prompt, sha = pc.load_prompt('counterfactuals_alt4.md')
    model = pc.model_for(a.api, a.generator, a.model)
    asker = pc.Asker(pc.make_client(a.api), model, pc.provider_body(a.api, a.or_provider, None))
    try:
        asker.ask_logprobs(None, 'Is 2 + 2 = 4? (A) Yes (B) No. Answer with a single letter.', top=5, max_tokens=1)
    except pc.NoLogprobs as e:
        raise SystemExit('needs token logprobs: %s' % e)
    css = CSS(asker, asker, a.inner, 0)
    done = {r['id']: r for r in json.load(open(a.out, encoding='utf-8'))} if os.path.exists(a.out) else {}
    todo = [r for r in old if done.get(r['id'], {}).get('status') != 'ok']
    print('probe prompt check | %s | %d chains, %d to run' % (model, len(old), len(todo)), flush=True)
    t0 = time.time()
    for r in todo:
        try:
            res = run_chain(r, asker, css, prompt, a.inner)
        except pc.APIGaveUp as e:
            res = {'id': r['id'], 'status': 'error', 'error': str(e)[:500]}
        res['config_check'] = {'probe_prompt': 'counterfactuals_alt4.md', 'probe_sha': sha, 'old_file': a.old}
        done[r['id']] = res
        pc.save_json(a.out, list(done.values()))
        usd = (asker.tokens['in'] / 1e6 * pin + asker.tokens['out'] / 1e6 * pout) if pin is not None else None
        print('  %-12s %-5s | %.0fs | %s' % (r['id'], res['status'], time.time() - t0,
                                           pc.spend(asker.tokens, pin, pout)), flush=True)
        if a.budget is not None and usd is not None and usd >= a.budget:
            print('budget reached ($%.2f of $%.2f); re-run to continue' % (usd, a.budget))
            break


def nums_added_removed(original, probe):
    a, b = pc.probe_parts(original), pc.probe_parts(probe)
    if not a or not b:
        return None
    ca, cb = Counter(pc._nums(a[1] or a[2])), Counter(pc._nums(b[1] or b[2]))
    return sum((cb - ca).values()), sum((ca - cb).values())


def describe(name, chains):
    steps = [(c, i, r) for c in chains for i, r in c['css'].items() if r and r.get('shortened')]
    typed = [(c, i, r, a) for c, i, r in steps for a in r.get('alts') or [] if a.get('source') == 'edit']
    L = ['### %s' % name, '',
         '- shortened steps: %d; typed probes kept: %d (%.2f per step); steps with at least one typed probe: %d'
         % (len(steps), len(typed), len(typed) / max(1, len(steps)),
            sum(any(a.get('source') == 'edit' for a in r.get('alts') or []) for _, _, r in steps))]
    by = Counter()
    ok = Counter()
    for c, i, r, a in typed:
        slot = OLD_TO_NEW.get(a['slot'], a['slot'])
        actual = OLD_TO_NEW.get(a['type'], a['type'])
        by[slot] += 1
        if slot == 'reading':
            ar = nums_added_removed(r['text'], a['text'])
            ok[slot] += ar in ((1, 0), (0, 1))
        else:
            ok[slot] += actual == slot
    L.append('- kept typed probes per slot, and share that make the change asked for: '
             + '; '.join('%s %d (%.0f%%)' % (s, by[s], 100 * ok[s] / by[s]) for s in NEW_SLOTS if by[s]))
    err = [(c, r) for c in chains if c['label'] != -1 for i, r in c['css'].items() if i == c['label'] and r]
    with_typed = [(c, r) for c, r in err if any(a.get('source') == 'edit' for a in r.get('alts') or [])]
    beats = sum(any(a.get('source') == 'edit' and a['p'] > r['p'] for a in r['alts']) for _, r in with_typed)
    L.append('- first-error steps: %d; with a typed probe: %d; where a typed probe beats the step: %d'
             % (len(err), len(with_typed), beats))
    for lbl, src in (('all probes', None), ('typed probes only', 'edit')):
        pos, neg = [], []
        for c in chains:
            for i, r in c['css'].items():
                if not r or r.get('p') is None or (c['label'] != -1 and i > c['label']):
                    continue
                ps = [a['p'] for a in r.get('alts') or [] if src is None or a.get('source') == src]
                if not ps:
                    continue
                s = lg(r['p']) - sum(lg(x) for x in ps) / len(ps)
                (pos if i == c['label'] else neg).append(-s)
        L.append('- step AUROC of Sens (%s): %s on %d error / %d correct steps'
                 % (lbl, F.fmt(F.auroc(pos, neg)), len(pos), len(neg)))
    L.append('')
    L.append('| R-CSA, frozen weights | TP/FN/FP/TN | Rec | Spec | F1 | Exact | PB F1 | chain AUROC |')
    L.append('|---|---|---|---|---|---|---|---|')
    t_dev, _ = tune(chains, 'css', s_css_full, [FROZEN], 'recall:0.8')
    for lbl, t in (('frozen t = %.3f' % FROZEN_T, FROZEN_T), ('t re-set on these chains = %.3f' % t_dev, t_dev)):
        s = F.stats(chains, preds_for(chains, 'css', s_css_full, t, FROZEN))
        fp = s['n_cor'] - s['clean']
        L.append('| %s | %d/%d/%d/%d | %.2f | %.2f | %.2f | %d/%d | %.2f | %.2f |'
                 % (lbl, s['flagged_wrong'], s['n_wrong'] - s['flagged_wrong'], fp, s['clean'], s['rec'],
                    s['spec'], s['f1'], s['exact'], s['n_wrong'], s['pbf1'],
                    F.chain_auroc(chains, 'css', s_css_full, FROZEN)))
    return L


def cmd_compare(a):
    new_ok = {r['id'] for r in json.load(open(a.new, encoding='utf-8')) if r.get('status') == 'ok'}
    tmp = a.new + '.ok.json'
    old = [r for r in json.load(open(a.old, encoding='utf-8')) if r['id'] in new_ok]
    pc.save_json(tmp, old)
    pt, cf = a.prefix + '_ptrue_full.json', a.prefix + '_cfq.json'
    o, _, _ = load(a.labels, tmp, None, None, ptrue_full_path=pt, cfq_path=cf)
    n, _, _ = load(a.labels, a.new, None, None, ptrue_full_path=pt, cfq_path=cf)
    os.remove(tmp)
    ids = {c['id'] for c in o} & {c['id'] for c in n}
    o = [c for c in o if c['id'] in ids]
    n = [c for c in n if c['id'] in ids]
    L = ['# Probe prompt check: Feng-named slots (alt3) vs renamed slots (alt4)', '',
         '%d chains (%d wrong). Same rewritten steps, same step judgements, same re-derivations, same 2b and 2c; '
         'only the typed probes differ. Dev set: in-sample.' % (len(o), sum(c['label'] != -1 for c in o)), '']
    L += describe('Old prompt (counterfactuals_alt3.md)', o) + [''] + describe('New prompt (counterfactuals_alt4.md)', n)
    txt = '\n'.join(L)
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
    r.add_argument('--old', required=True, help='saved css.py output whose steps, judgements and re-derivations are reused')
    r.add_argument('--out', required=True)
    r.add_argument('--limit', type=int, default=None)
    r.add_argument('--or-provider', default=None)
    r.add_argument('--inner', type=int, default=6)
    r.add_argument('--price', default=None, help='USD per million tokens IN,OUT')
    r.add_argument('--budget', type=float, default=None)
    c = sub.add_parser('compare')
    c.add_argument('--old', required=True)
    c.add_argument('--new', required=True)
    c.add_argument('--labels', required=True)
    c.add_argument('--prefix', required=True, help='path prefix of the _ptrue_full.json and _cfq.json files')
    c.add_argument('--md', default=None)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else cmd_compare(a)


if __name__ == '__main__':
    main()
