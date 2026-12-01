# R-CSA

Code and data for my master's thesis *Reasoning Level Hallucination Detection in Language Models via
Counterfactual Sensitivity Analysis* (ELTE).

R-CSA (Reasoning-level Counterfactual Sensitivity Analysis) looks for the first wrong step in a
model's chain of thought, using only the model that wrote the chain. It extends the counterfactual
probing of Feng (2025, [arXiv:2508.01862](https://arxiv.org/abs/2508.01862)) from single statements
to the steps of a reasoning chain. For each step the model judges its own step against counterfactual
probes of it, and against versions of the question with one number changed. The first step whose
score falls below a threshold is reported as the error.

    S_k = λ·Sens_k − κ·F_k + Conf_k + w·a_k + m·ln n
    predicted error = first k with S_k ≤ t   (none: the chain is predicted correct)

Sens_k is the step sensitivity (the judge's logit for the step minus the mean over its probes), F_k
the share of question probes the step fails, Conf_k the logit of P(TRUE) for the step, a_k the share
of re-derivations that reach the step's value, and n the number of steps.

## Datasets

| Benchmark | Dev set (settings chosen here) | Test set (run once) | Models |
|---|---|---|---|
| GSM8K | 200 questions from the GSM8K train split | 400 questions from GSM8K-Platinum | Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 |
| MATH Level 5 | 200 Level 5 questions from the MATH train split | 400 Level 5 questions from the MATH test split, excluding MATH-500 | Qwen2.5-7B-Instruct |
| GSM8K, pre-registered | - | 384 GSM8K-Platinum chains, hypotheses fixed before any output | Mistral-NeMo-12B-Instruct |
| MATH Level 5, transfer check | - | 100 Level 5 questions, Llama's GSM8K setting unchanged | Llama-3.1-8B-Instruct |
| StrategyQA (yes/no) | 200 questions from the StrategyQA train split, threshold by 5-fold cross-validation | - | all three |
| TruthfulQA (open questions) | 200 questions, chains written by the model, threshold by 5-fold cross-validation | - | Llama-3.1-8B-Instruct |
| Track A (injected errors) | - | 200 correct chains on new template questions, 100 with one injected error | Llama-3.1-8B-Instruct |
| TruthfulQA (Feng's setting) | - | 200 standalone statements, 100 truthful and 100 misleading | Llama-3.1-8B-Instruct |

Early method choices (step shortening, probe types) were made on two code-generated sets of 100
word problems each, built from templates with known answers and reference steps
(`src/make_synthetic.py`, `data/synthetic`). They were used only for development, not for testing.
Track A draws new questions from the same templates with a new seed (`data/tracka`); the model's
correct chains get one error of a known type at a known step (`src/inject_errors.py`), so the
labels are known by construction.

StrategyQA and TruthfulQA chains have no arithmetic, so `src/css_fact.py` takes the place of
`src/css.py` there: each step is rewritten as a claim and probed with Feng's probe types; there are
no re-derivations and no question probes.

Each model solves the questions itself and judges its own steps. First-error labels were proposed
by a script and an LLM assistant, then confirmed by hand, by one annotator. For the MATH transfer
check and NeMo they were confirmed after the method had been run. The question files are in
`data/dev` and `data/test`, the solved and labelled chains in `data/dev` and `results/test`.

## Settings

λ, κ, w, m and t are chosen on each model's own dev set: among settings that flag at least 80% of
the wrong dev chains, the one with the fewest false alarms (ties: more exact first-error hits).

| Model | λ | κ | w | m | t | File |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 1 | 2 | 1 | 0 | −2.6346 | `results/dev/css_frozen_llama31-8b.json` |
| Mistral-7B | 0 | 4 | 8 | 0.5 | 6.9737 | `results/dev/css_frozen_mistral7b_permodel.json` |
| Qwen2.5-7B | 0.5 | 8 | 1 | 1 | 2.9319 | `results/dev/css_frozen_qwen25-7b_math5_permodel.json` |

The Mistral and Qwen tests were first scored with Llama's weights and only the threshold set on
their own dev set (`results/dev/css_frozen_mistral7b.json`, `results/dev/css_frozen_qwen25-7b_math5.json`).
Per-model weights were adopted after that. Nothing was chosen on test data, but the per-model
Mistral and Qwen numbers are a recalibration made after the first test results were known, not an
untouched held-out run. Both are reported below; numbers in parentheses use Llama's weights. NeMo
uses Llama's weights, as fixed in its pre-registration. Mistral's selected setting has λ = 0, so its
score has no step-sensitivity term.

## Results

F1 is detection of wrong chains; PB F1 is the ProcessBench metric for locating the first error;
chain AUROC ranks wrong against correct chains without a threshold.

| Method | Llama / GSM8K | Mistral / GSM8K | Qwen / MATH-L5 | NeMo / GSM8K |
|---|---|---|---|---|
| **Chain AUROC** | | | | |
| R-CSA (ours) | 0.77 | 0.78 (0.74) | 0.77 (0.75) | 0.78 |
| Feng (2025) | 0.50 | 0.53 | 0.51 | 0.50 |
| Simple Confidence | 0.50 | 0.54 | 0.55 | - |
| P(TRUE) alone | 0.72 | 0.69 | 0.78 | 0.75 |
| SelfCheckGPT | 0.91 | 0.88 | 0.89 | - |
| **Detection F1** | | | | |
| R-CSA (ours) | 0.46 | 0.69 (0.67) | 0.74 (0.73) | 0.45 |
| Feng (2025) | 0.29 | 0.60 | 0.68 | 0.29 |
| Simple Confidence | 0.29 | 0.62 | 0.65 | - |
| P(TRUE) alone | 0.39 | 0.66 | 0.74 | - |
| SelfCheckGPT | 0.62 | 0.80 | 0.84 | - |
| ProcessBench critic | 0.29 | 0.59 | 0.63 | - |
| **PB F1** | | | | |
| R-CSA (ours) | 0.40 | 0.41 (0.39) | 0.33 (0.30) | 0.56 |
| P(TRUE) alone | 0.43 | 0.35 | 0.30 | 0.47 |
| ProcessBench critic | 0.16 | 0.26 | 0.24 | - |

Test sets: Llama 400 chains (67 wrong), Mistral 399 (175), Qwen 390 (203), NeMo 384 (67 with a
wrong answer). NeMo's chain AUROC and F1 are the pre-registered comparison on answer-correctness
labels; its PB F1 is post-hoc, on 58 first-error labels (9 answer-wrong chains have correct
reasoning), with a cross-validated threshold. NeMo's P(TRUE) AUROC is on the 400-chain cohort, where
R-CSA also has 0.78.

R-CSA detects wrong chains better than Feng's method on every math test, with or without per-model
weights (chain AUROC +0.27, +0.25 (+0.21), +0.27 (+0.24); NeMo +0.28; paired bootstrap intervals
exclude zero). Against its own P(TRUE) term the gain is smaller: +0.05 on Llama and +0.08 (+0.05) on
Mistral, while on Qwen R-CSA is not better (−0.015, interval includes zero; −0.036 with Llama's
weights, significant). It locates the first error better than the same model used as a ProcessBench
critic on all three tests, but significantly better than P(TRUE) alone only on Mistral (+0.06; with
Llama's weights the interval includes zero). Exact first-error hits:
18/67, 56/175 and 44/203 (41/203). SelfCheckGPT is the stronger chain detector but does not locate
the error, and uses about 109 calls per Llama chain against 57 for R-CSA and 4.4 for P(TRUE) alone.

| Setting | R-CSA PB F1 | P(TRUE) PB F1 | Critic PB F1 | R-CSA AUROC | Feng AUROC | SelfCheckGPT AUROC |
|---|---|---|---|---|---|---|
| MATH-L5 transfer, Llama | 0.19 | 0.22 | - | 0.64 | - | - |
| StrategyQA, Llama | 0.29 | 0.27 | 0.02 | 0.66 | 0.67 | 0.76 |
| StrategyQA, Mistral | 0.15 (0.16) | 0.15 | 0.00 | 0.49 (0.50) | 0.60 | 0.71 |
| StrategyQA, Qwen | 0.26 | 0.24 | 0.32 | 0.59 (0.58) | 0.59 | 0.80 |
| TruthfulQA, Llama | 0.24 | 0.22 | 0.00 | 0.59 | 0.57 | 0.65 |
| Track A, Llama | 0.70 | 0.52 | 0.30 | 0.94 | 0.46 | 0.99 |

The math results do not transfer. With Llama's GSM8K setting unchanged, MATH Level 5 drops chain
AUROC from 0.77 to 0.64 and PB F1 from 0.40 to 0.19 (94 chains, 75 wrong). On StrategyQA and
TruthfulQA, R-CSA is close to Feng and below SelfCheckGPT; for Mistral and Qwen almost half of the
StrategyQA steps get P(TRUE) >= 0.999, and Mistral's score on text reduces to P(TRUE) plus constants. On Track A
R-CSA locates 68 of 100 injected errors exactly with 27 false alarms on 100 clean chains (P(TRUE)
alone: 65 and 57). Injected errors are easier to find than natural ones, so these numbers are upper
bounds. Feng's method on 196 TruthfulQA statements reaches F1 0.68 (0.816 in his paper), with AUROC
0.61 against 0.67 for Simple Confidence.

## Usage

```bash
pip install -r requirements.txt
cp env.example .env   # add your OpenRouter key
python -m pytest -q tests
```

Everything below recomputes the tables from the saved runs, with no API calls.

```bash
# Llama dev table
python src/css_eval.py --labels data/dev/dev_llama31-8b_solved.json \
    --css results/dev/dev_llama31-8b_css2.json --feng results/dev/dev_llama31-8b_feng.json \
    --critic results/dev/dev_llama31-8b_critic.json --ptrue-full results/dev/dev_llama31-8b_ptrue_full.json \
    --cfq results/dev/dev_llama31-8b_cfq.json --ablations --frozen results/dev/css_frozen_llama31-8b.json

# Test tables (TAG, LABELS, FROZEN):
#   llama31-8b       _solved.json       css_frozen_llama31-8b.json
#   mistral7b        _solved.json       css_frozen_mistral7b_permodel.json   (or css_frozen_mistral7b.json)
#   qwen25-7b_math5  _le40_solved.json  css_frozen_qwen25-7b_math5_permodel.json   (or css_frozen_qwen25-7b_math5.json)
T=results/test/test_${TAG}
python src/css_eval.py --labels ${T}${LABELS} --css ${T}_css.json --feng ${T}_feng.json --critic ${T}_critic.json \
    --selfcheck ${T}_selfcheck.json --ptrue-full ${T}_ptrue_full.json --cfq ${T}_cfq.json --ablations \
    --frozen results/dev/${FROZEN}

# Per-model settings, chosen on the dev set (Mistral; for Qwen use dev_qwen25-7b_math5 and its _le40 labels)
D=results/dev/dev_mistral7b
python src/css_eval.py --labels data/dev/dev_mistral7b_solved.json --css ${D}_css2.json --feng ${D}_feng.json \
    --critic ${D}_critic.json --selfcheck ${D}_selfcheck.json --ptrue-full ${D}_ptrue_full.json --cfq ${D}_cfq.json \
    --ablations --rule recall:0.8 --freeze results/dev/css_frozen_mistral7b_permodel.json
# chain AUROC and paired intervals, both settings
python src/check_permodel.py

# NeMo: pre-registered detection, then first-error localization
T=results/test/test_nemo12b
python src/check_chain_detection.py --solved ${T}_solved.json --css ${T}_css.json --ptrue ${T}_ptrue_full.json \
    --cfq ${T}_cfq.json --stated ${T}_stated_conf.json --feng ${T}_feng.json
python src/css_eval.py --labels ${T}_solved.json --css ${T}_css.json --feng ${T}_feng.json \
    --ptrue-full ${T}_ptrue_full.json --cfq ${T}_cfq.json --cv 5 \
    --weights-from results/dev/css_frozen_llama31-8b.json --rule recall:0.8

# MATH Level 5 transfer check
T=results/test/test_llama31-8b_math5
python src/css_eval.py --labels ${T}_solved.json --css ${T}_css.json --ptrue-full ${T}_ptrue_full.json \
    --cfq ${T}_cfq.json --frozen results/dev/css_frozen_llama31-8b.json

# StrategyQA (TAG = llama31-8b, mistral7b, qwen25-7b; WEIGHTS = css_frozen_llama31-8b.json,
# css_frozen_mistral7b_permodel.json, css_frozen_qwen25-7b_math5_permodel.json)
D=results/dev/dev_${TAG}_sqa
python src/css_eval.py --labels data/dev/dev_${TAG}_sqa2_solved.json --css ${D}_css.json --feng ${D}_feng.json \
    --critic ${D}_critic.json --selfcheck ${D}_selfcheck.json --ptrue-full ${D}_ptrue_full.json \
    --weights-from results/dev/${WEIGHTS} --rule recall:0.8 --cv 5

# TruthfulQA chains
D=results/dev/dev_llama31-8b_tqa
python src/check_text_table.py --labels data/dev/dev_llama31-8b_tqa_solved.json --css ${D}_css.json \
    --ptrue ${D}_ptrue_full.json --stated ${D}_stated_conf.json --feng ${D}_feng.json \
    --selfcheck ${D}_selfcheck.json --critic ${D}_critic.json

# Track A
S=results/tracka/tracka_llama31-8b
python src/css_eval.py --labels data/tracka/tracka_llama31-8b_inj.json --css ${S}_css.json --feng ${S}_feng.json \
    --critic ${S}_critic.json --selfcheck ${S}_selfcheck.json --ptrue-full ${S}_ptrue_full.json --cfq ${S}_cfq.json \
    --frozen results/dev/css_frozen_llama31-8b.json

# TruthfulQA statements (Feng's setting), the research-plan analyses, component and judge-context analyses
python src/score_statements.py results/truthfulqa/truthfulqa_llama31-8b_feng.json
python src/plan_analyses.py
python src/check_rq_numbers.py
python src/check_counterfactual_split.py
python src/check_judge_context.py --labels data/dev/dev_llama31-8b_solved.json \
    --cfq results/dev/dev_llama31-8b_cfq.json --ref context \
    --cond context results/dev/dev_llama31-8b_css2.json results/dev/dev_llama31-8b_ptrue_full.json \
    --cond alone results/dev/dev_llama31-8b_css2_alone.json results/dev/dev_llama31-8b_ptrue_full_alone.json
```

Pipeline: `pb_solve.py` (solve) → `css.py`, `css_cfq.py`, `pb_ptrue_full.py` (R-CSA stages; `css_fact.py`
and `pb_stated_conf.py` for text chains) → `css_eval.py` (score). Baselines: `pb_feng.py`,
`pb_critic.py`, `pb_selfcheck.py`. `notebooks/kaggle_vllm_run.ipynb` runs everything with an open
model on Kaggle, `notebooks/kaggle_vllm_strategyqa.ipynb` the StrategyQA runs.
