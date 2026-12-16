# SDE — Scientific Discovery Environment


[![CI](https://github.com/urstrulysarathi/SDE/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/urstrulysarathi/SDE/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10--3.14-blue)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/urstrulysarathi/SDE)](https://github.com/urstrulysarathi/SDE/releases)


Version 1.0.0 · Experimental research software · Creator: Sarathi Thangarasu

SDE is model-independent Python infrastructure for budget-limited experimentation, hypothesis revision, mathematical verification and scientific experience generation in synthetic environments. The core uses the Python standard library; optional neural training uses PyTorch and NumPy.

## Quick start

Python 3.10+ (declared minimum; not every Python version has been tested). From the repository root:

```sh
python3 -m unittest discover -s tests -v
python3 -m sde.model_cli --reference --domain orbital
python3 -m sde --episodes 200 --noise 0.1 --output experiences.jsonl
```

The reference fixture is not an AI model. For optional live inference, run a trusted local OpenAI-compatible endpoint and use `python3 -m sde.model_cli --model YOUR_INSTALLED_MODEL --domain orbital --output episode.json`. Native Ollama research runners use `live_integrated.py`, `live_adaptive.py` and `live_multidomain.py`. Their historical experiments used Qwen2.5:7b. Ollama and its model are not required for the core tests. Use `--help` on each runner before starting a benchmark.

## Architecture

- Mathematical worlds: hidden functions from five predefined families, budgeted observations and held-out prediction scoring.
- Physical worlds: mechanics, thermodynamics, orbital dynamics and first-order kinetics; known law families with hidden parameters and multiplicative log-normal noise.
- Scientific expression and hypothesis engines: restricted AST arithmetic, notation normalization, candidate history and duplicate detection.
- Estimation, noise-aware verification and adaptive experiment control: parameter estimates, nominal uncertainty intervals, residual checks, revision or abstention.
- SXE: extracts labelled hypothesis examples from historical investigation traces.
- SXM-01: experimental 19,457-parameter classifier for verifier consistency, not a general scientific reasoning model.

## Evidence

277 unit tests passed on the hardened source. Historical live orbital benchmark: 30/30; multi-domain benchmark: 106/120; blind equation discovery: 1/15. SXM-01 classified 47/56 held-out examples correctly, matching a linear baseline; live ranking did not improve success. See [BENCHMARKS.md](BENCHMARKS.md) for protocols and limitations.

## Reproduction

Historical reference experiments are in `benchmarks/`; reports in `research/`. `build_dataset.py` builds SXE partitions from saved traces. `train_scientific.py` trains SXM-01 using optional dependencies recorded in `requirements-training.txt` (historical environment, not a cross-platform lockfile). Preserve existing datasets and model outputs before rerunning these scripts. `evaluate_scientific.py` is the historical live ranking experiment; its original success-reporting bug is corrected by `repair_evaluation.py`. Use the corrected report for conclusions. `blind_discovery.py` runs the blind synthetic experiment. These live experiments require a compatible local model server and may be expensive. Public seeds are not secret evaluation holdouts.

## Scope and safety

SDE is not a sandbox, a real-world laboratory, or evidence of autonomous scientific breakthroughs. Physical tasks are parameter estimation under known laws. Verification consistency is not independent proof of truth. See [SECURITY.md](SECURITY.md). Related research includes DiscoveryWorld, BoxingGym, Science-Gym and LLM-SRBench; no first-of-kind or patent novelty claim is made.

## Licence and citation

Apache-2.0; see LICENSE and NOTICE. Cite using CITATION.cff. Historical documentation is preserved in `research/history/` and may contain superseded statements. Release is subject to owner approval before public distribution.
