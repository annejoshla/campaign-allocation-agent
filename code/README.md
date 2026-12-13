# Campaign budget agent

## Setup

The agent reads the campaign requests and evidence from `../dataset/`. From the repository root, activate the supplied virtual environment (or create one and install the listed dependencies):

```bash
source .venv/bin/activate
python -m pip install -r code/requirements.txt
```

Live mode loads the repository-root `.env` first and falls back to `code/.env`. Keep credentials there; `.env` is ignored by git. `MODEL_NAME` and `VLM_MODEL_NAME` select the text and vision models. `OPENAI_BASE_URL` is optional. No-LLM mode does not require an API key.

## Run

Generate all 500 plans deterministically without any model calls:

```bash
python -m agent.run --no-llm
```

The command writes `output.csv` at the repository root. Add `--sample` to process the 37 sample requests and write `output.sample.csv`, `--limit N` to bound a run, or `--workers N` to set concurrency (default 2). The legacy `--stub` flag remains an alias for `--no-llm`.

Live mode is optional:

```bash
python -m agent.run --workers 2
```

Successful model responses are cached under `.cache/llm/`. If HTTP 429 continues after exponential backoff and jitter, the run disables later model calls and reruns the interrupted case deterministically. The usage report records any model attempts made before that fallback.

## Deterministic plan design

- Join deliveries to campaign ads by `ad_id`, apply the inclusive `as_of` cutoff, and aggregate the requested confirmed outcome counts and spend by ad and eligible scope.
- Rank by the requested objective; allocate only where the secondary limit passes. For denominators below 20, use the conservative 95% Wilson bound. Respect scope caps, ad spend caps, and remaining fulfillment capacity; leave unsupported budget unallocated.
- Cite the actual scope, delivery, outcome, secondary, ad-limit, A/B-test, or video-segment source IDs used.
- Use completed A/B results when available; otherwise propose a one-element test with arms, a decision rule, both-arm cost when prices are supplied, remaining rollout budget, and observed reporting-window timing.
- Creative notes quote the ad catalog's exact copy and CTA or cite measured video segment timestamps. The supplied `ads` table has no separate visual-tag field, so the deterministic path does not invent image tags or scene descriptions. New-creative briefs use the top supported ad's copy and CTA as the factual basis for the headline and scene brief.

## Evaluation and usage

Run the sample and full evaluators without the optional LLM judge:

```bash
PYTHONPATH=code python -m evaluation.evaluate --output output.sample.csv --requests dataset/sample_marketing_requests.csv --report code/evaluation/sample_evaluation.md
PYTHONPATH=code python -m evaluation.evaluate --output output.csv --report code/evaluation/evaluation.md
PYTHONPATH=code python -m evaluation.usage_report --output output.csv
```

The evaluator checks evidence ownership and dates, recomputes primary/secondary metrics, checks test designs, and validates budgets, eligibility, and spend caps. The usage report is generated from the final 500-case manifest and run-scoped model-call log; no-LLM runs report zero model calls, tokens, and cost, while fallback runs list calls made before the 429.

## Package

From the repository root, create the submission archive with the solution files at the archive root and without local environments, credentials, caches, logs, or the supplied dataset:

```bash
(cd code && zip -r ../code.zip . -x '.env' '.cache/*' '.venv/*' 'logs/*' '__pycache__/*' '*/__pycache__/*' '*.pyc' '.pytest_cache/*')
```
