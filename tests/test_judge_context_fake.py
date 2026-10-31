import math

import css_fact as CF
import pb_common as pc
import pb_ptrue_full as PF
import rejudge as RJ
from pb_selfprobe import Runner

Q = 'Who has more descendants, Genghis Khan or Julius Caesar?'
STEPS = ['Genghis Khan had about 16 children.', 'Julius Caesar had three children.']


class Recording:
    model = 'fake'

    def __init__(self, ptrue=False):
        self.tokens = {'in': 0, 'out': 0}
        self.errors = {}
        self.seen = []
        self.ptrue = ptrue

    def ask(self, system, user, max_tokens=0, temperature=0):
        raise AssertionError('nothing should be generated')

    def ask_logprobs(self, system, user, top=20, max_tokens=1, temperature=0.0):
        self.seen.append(user)
        a, b = ('TRUE', 'FALSE') if self.ptrue else (' A', ' B')
        return None, [(a, math.log(0.7)), (b, math.log(0.3))]


def prev_record():
    rows = [{'i': k, 'text': s, 'text_full': s, 'shortened': False, 'p': 0.9, 'p_cf': 0.5,
             'alts': [{'text': s.replace('had', 'never had'), 'source': 'edit', 'slot': 'logical',
                       'type': 'logical', 'p': 0.2}], 'dropped': {}, 'regen': []} for k, s in enumerate(STEPS)]
    return {'id': 'tqa_1', 'subset': 'gsm8k', 'generator': 'x', 'label': 1, 'problem': Q, 'steps': rows,
            'status': 'ok', 'config': {}}


def judged(ctx):
    j = Recording()
    css = CF.FactCSS(Recording(), j, inner=2, open_q=True, judge_ctx=ctx, reuse='ctx.json')
    rec = {'id': 'tqa_1', 'subset': 'gsm8k', 'generator': 'x', 'label': 1, 'problem': Q, 'steps': STEPS}
    o = css.run(rec, prev_record())
    assert o['status'] == 'ok', o
    return css, j.seen, o


def test_css_fact_question_context_shows_question_not_previous_steps():
    css, seen, o = judged('question')
    assert css.config()['judge_context'] == 'question'
    assert all(Q in u and 'Previous steps' not in u for u in seen)
    assert not any(STEPS[0] in u for u in seen if STEPS[1] in u.split('Now the real step.')[-1])
    assert all(r['p_cf'] is None for r in o['steps'])


def test_css_fact_prior_context_shows_previous_steps_not_question():
    css, seen, o = judged('prior')
    assert css.config()['judge_context'] == 'prior'
    assert all(Q not in u and 'Question:' not in u.split('Now the real step.')[-1] for u in seen)
    last = [u for u in seen if u.rstrip().split('Step: ')[-1].startswith('Julius')]
    assert last and all('1. ' + STEPS[0] in u.split('Now the real step.')[-1] for u in last)


def test_css_fact_none_keeps_saved_config():
    css = CF.FactCSS(Recording(), Recording(), inner=1, open_q=True, alone=True, reuse='x.json')
    assert css.config()['judge_context'] == 'none'
    assert css.config()['judge_sha'] == pc.load_prompt('step_judge_alone.md')[1]


def test_pb_ptrue_full_contexts():
    rec = {'id': 'tqa_1', 'subset': 'gsm8k', 'generator': 'x', 'label': 1, 'problem': Q, 'steps': STEPS}
    for ctx, has_q, has_prior in (('neutral', True, True), ('question', True, False), ('prior', False, True),
                                  ('none', False, False)):
        f = Recording(ptrue=True)
        rn = Runner(f, feng=False, chunk=4, inner=1, prior_label='accepted', conf_mode='ptrue')
        prompt, sha = pc.load_prompt(PF.CONTEXT_PROMPTS[ctx])
        out = PF.run(rn, rec, 1, {'context': ctx}, prompt)
        assert out['status'] == 'ok' and abs(out['steps'][1]['p_full'] - 0.7) < 1e-9
        second = [u for u in f.seen if STEPS[1] in u][0]
        assert (Q in second) == has_q, ctx
        assert (('1. ' + STEPS[0]) in second) == has_prior, ctx
        assert 'accepted' not in second, ctx


def test_rejudge_keeps_everything_but_the_judge():
    prev = prev_record()
    prev['steps'][0]['regen'] = ['x = 1', 'x = 2']
    prev['steps'][0]['regen_agree'] = 1
    j = Recording()
    o = RJ.Rejudge(j, inner=2).run(prev, {'judge_context': 'none'})
    assert o['status'] == 'ok'
    assert all(Q not in u and 'Previous steps' not in u for u in j.seen)
    assert len(j.seen) == 4
    s0 = o['steps'][0]
    assert s0['regen'] == ['x = 1', 'x = 2'] and s0['regen_agree'] == 1
    assert abs(s0['p'] - 0.7) < 1e-9 and abs(s0['alts'][0]['p'] - 0.7) < 1e-9 and s0['p_cf'] is None
    assert [a['text'] for a in s0['alts']] == [a['text'] for a in prev_record()['steps'][0]['alts']]


def test_stated_conf_parsing_and_prompt():
    import pb_stated_conf as SC
    assert SC.parse_conf('0.85') == 0.85 and SC.parse_conf('Confidence: 80%') == 0.8
    assert SC.parse_conf('1') == 1.0 and SC.parse_conf('90') == 0.9 and SC.parse_conf('no idea') is None

    class Ask:
        model = 'fake'
        tokens = {'in': 0, 'out': 0}
        errors = {}
        seen = []

        def ask(self, system, user, max_tokens, temperature):
            self.seen.append((user, temperature))
            return '0.7'
    a = Ask()
    prompt, _ = pc.load_prompt('step_stated_conf.md')
    rec = {'id': 'tqa_1', 'subset': 'gsm8k', 'generator': 'x', 'label': 1, 'problem': Q, 'steps': STEPS}
    out = SC.run(a, prompt, rec, 1, {}, 0.1)
    assert out['status'] == 'ok' and [s['conf'] for s in out['steps']] == [0.7, 0.7]
    assert all(Q not in u and t == 0.1 for u, t in a.seen)
