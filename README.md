# tau-support-agent

A customer support agent for an online shop. It handles returns, exchanges, cancellations and order changes by calling tools, and it is measured on the retail domain of [τ-bench](https://github.com/sierra-research/tau2-bench/tree/v1.0.1).

The question behind the project: can a small open model, wrapped in a safety gate written in ordinary code, make fewer wrong changes than the same model alone?

**Status:** the evaluation code and the baseline config are ready. The agent and its safety gate come next.

## What is measured

| Metric | Meaning |
| --- | --- |
| pass^1 | Chance that one attempt at a task succeeds |
| pass^4 | Chance that four attempts at a task all succeed |
| Wrong-change rate | Share of conversations that end in the wrong state after a completed change that is not in the reference solution |
| Missed-request rate | Share of conversations that end in the wrong state because a required change was never made |

pass^k follows the [τ-bench paper](https://arxiv.org/abs/2406.12045). Intervals come from resampling tasks, because attempts at the same task are not independent.

## Reference point

The benchmark ships GPT-4.1 retail runs with 4 attempts per task. This repo's report gives:

| Metric | GPT-4.1 |
| --- | --- |
| conversations | 456 |
| tasks | 114 |
| pass^1 | 74.1% |
| pass^1 95% | 68% to 80% |
| pass^4 | 52.6% |
| pass^4 95% | 44% to 61% |
| wrong-change rate | 16.7% |
| missed-request rate | 5.7% |
| infrastructure errors | 0 |
| agent calls (median) | 12 |
| agent tokens (mean) | 57,913 |
| customer tokens (mean) | 6,029 |
| seconds (median) | 62 |

Those runs used an earlier version of the benchmark and its standard customer, so they are background and not a direct comparison.

## Setup

You need Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
git clone --depth 1 -b v1.0.1 https://github.com/sierra-research/tau2-bench ../tau2-bench
uv venv
uv pip install -e ../tau2-bench -e ".[dev]"
ollama pull qwen3.5:4b-q4_K_M   # agent
ollama pull phi4:14b            # judge
```

The simulated customer is Gemini 3.5 Flash-Lite. Put `GEMINI_API_KEY=...` in a `.env` file in this folder or a parent folder. The free tier allows about 500 requests a day, which is roughly 50 conversations.

## The simulated customer

The customer is not part of the agent, but its mistakes can make a good agent look bad. Each candidate was checked by reading its conversations. A conversation counts as spoiled when a customer mistake changed the result.

| Customer | Spoiled |
| --- | --- |
| Qwen3.5 9B, local, thinking off | 6 of 10 |
| Gemini 3.5 Flash-Lite, minimal thinking | 6 of 10 |
| Gemini 3.5 Flash-Lite, high thinking | 3 of 10 |
| Gemini 3.5 Flash-Lite, high thinking, with an added rule | 4 of 30 |

The added rule tells the customer not to hang up before the agent has finished. It is in the config file and is not part of the standard benchmark, so **scores here are not comparable with published τ-bench scores**. All agent versions in this repo face the same customer.

## Run

```bash
uv run --no-sync tau-support-run configs/00_baseline.yaml --tasks 0,11   # two tasks
uv run --no-sync tau-support-run configs/00_baseline.yaml                # all 74 training tasks
uv run --no-sync tau-support-judge configs/00_baseline.yaml ../tau2-bench/data/simulations/00_baseline/results.json
uv run --no-sync tau-support-report ../tau2-bench/data/simulations/00_baseline
uv run --no-sync pytest
```

A run stops when the daily limit is reached. Run the same command later to resume. The judge runs afterwards as a separate step, so its large model never competes with the agent for memory.

Experiments use the training tasks only. A config that uses the 40 test tasks is refused unless it sets `final: true`.
