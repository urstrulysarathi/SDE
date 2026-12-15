# SDE — Scientific Discovery Environment

Version 1.0.0 | Experimental research framework — prepared for release, pending owner approval

A dependency-free Python laboratory for procedural mathematical law discovery. An agent observes a hidden function through budget-limited experiments and submits a predictive hypothesis. The trusted evaluator scores it once on 64 seeded held-out inputs.

## Quick start

Python 3.10+; from this directory:

```sh
python3 -m unittest discover -s tests -v
python3 -m sde --episodes 200 --noise 0.1 --output experiences.jsonl
```

## Agent integration

```python
from sde import World, Hypothesis, run_episode, baseline

def agent(state):
    # Replace this with a model adapter. Return one action per call.
    return baseline(state)

record = run_episode(World(seed=123), agent)
print(record['result'])
```

An agent receives domain, candidate families, remaining budget, noise standard deviation and observations. Return `{'experiment': x}` or `{'submit': Hypothesis(family, coefficients)}`. Coefficients follow the basis order: linear [1,x], quadratic [1,x,x²], cubic [1,x,x²,x³], exponential [1,exp(x)], sinusoidal [1,sin(x),cos(x)]. Inputs are restricted to [-2,2]. The reference agent fits candidates by least squares, compares prediction errors on held-out observations, and refits the selected candidate. It uses up to 12 experiments; budgets below six are not supported by its discovery strategy (it submits a trivial hypothesis). Custom agents can use smaller budgets.

## Dataset

JSONL records contain schema_version, noise, budget, observations (x,y), hypothesis (family, coefficients), result (RMSE, success, experiments, family_match). These are reference-solver trajectories, not LLM-generated data. Success means held-out noiseless RMSE <= max(1e-6, 2*noise). Family accuracy is reported separately. See benchmarks/ for actual outputs.

## Security and scope

The state interface does not disclose the law or seed; submissions are final and invalid inputs are rejected. This is not a security sandbox: Python callbacks in the same process can introspect objects, and known seeds can reveal truth. Run untrusted agents in isolated processes with a restricted RPC interface and secret evaluator seeds before adversarial evaluation. No external AI model was tested. No training improvement, novelty, reward-hacking resistance, or physical scientific discovery is established. Only five fixed mathematical families are supported. The previous quadratic Laboratory API is retained.

## Publication

Release package prepared privately; no public licence selected or applied. Review ownership, licensing, prior art and release approval before distribution.

## RC2: adaptive scientific experimentation

Use `from sde.adaptive import adaptive` and pass it to `run_episode(World(seed=42), adaptive)`. The original CLI remains the RC1 baseline. `assess(state)` returns fitted competing hypotheses, relative BIC-style weights and a residual-based inconsistency flag. These weights are heuristic, not calibrated probabilities; the flag is not a formal hypothesis test. The adaptive policy uses weighted prediction disagreement and space filling, with five initial fixed probes and early stopping only for noiseless cases. No external dependencies.

Run `python -m unittest discover -s tests -v` and `python -m benchmarks.run_rc2` from the project root. Results in `benchmarks/rc2.json` compare 200 paired seeds per noise level (0, 0.1, 0.3), each with budget 12. Success uses the existing noise-dependent RMSE threshold; family identification is separately measured. These are reference solver results, not LLM or training results. No independent holdout study of policy tuning, formal uncertainty calibration, or security isolation is claimed. No licence or publication authorization has been applied.

## RC3: physical parameter discovery

Four idealized environments: Newtonian acceleration (constant mass), calorimetry (no heat loss or phase change), circular Keplerian orbits (two-body approximation), and first-order reaction decay (constant rate). Inputs and outputs carry SI or explicitly named concentration units. The law family is known; one continuous parameter is hidden. This is parameter estimation, not novel law discovery. Noise is multiplicative log-normal with log standard deviation 0–0.2. The reference agent uses known inverse equations, one observation when noiseless and twelve repeated observations by default otherwise. The mathematical RC2 adaptive agent remains separate.

Run `python -m unittest discover -s tests -v` and `python -m benchmarks.run_rc3` from the repository root. The latter exports 1,200 episodes and summary JSON. Success means relative prediction RMSE on 64 held-out input combinations <= max(1e-8, 2*noise). Seeds 0–99 are reused across conditions; this is not 1,200 independent worlds. No external AI model or real experimental data was used. Hidden parameters are not securely isolated from untrusted Python code. No training benefit or scientific novelty is established.

## RC4: model integration

Run `python -m sde.model_cli --reference --domain math` for a deterministic protocol smoke test. For a local OpenAI-compatible model server (e.g. Ollama), start the server and download a model separately, then run `python -m sde.model_cli --model YOUR_INSTALLED_MODEL --domain orbital --output episode.json`. Set `--url` to the full chat-completions endpoint if different; optionally set `SDE_API_KEY` in your environment for an authenticated trusted endpoint. Remote endpoints receive experimental observations. Use HTTPS for remote endpoints. Never put credentials in source code. Supported domains: math, mechanics, thermodynamics, orbital, kinetics.

The hardened V1.0 runner sends public state and previous validation feedback each turn, validates one JSON action, enforces experiment and invalid-action budgets, and scores a single final submission. It does not execute model-generated code. It is not a security sandbox. The reference transport is a deterministic fixture, not an LLM. Actual model compatibility and performance have not been verified. The local HTTP fixture tests request/response handling only. Run `python -m benchmarks.run_rc4` to reproduce the protocol benchmark. No live endpoint or API credential was available during development.

## RC5: hardened evaluation (experimental)
Use `sde.secure.evaluate(transport, domain, noise, budget)` for single-use sessions with random private seeds, strict JSON actions, invalid-action lockout and terminal-only scores. The caller must be trusted; arbitrary Python transports run in the same process and are NOT sandboxed. Explicit seeds are for reproducible research only. The V1.0 CLI now uses this hardened runner and defaults to a private random seed. `python -m benchmarks.run_rc5` runs 500 reference-agent episodes. `python -m unittest discover -s tests -v` runs regression and adversarial tests. Seed namespace auditing detects identifier overlap only, not equivalent equations or data contamination. No model training, live LLM testing, or formal security audit was performed. Success thresholds remain inherited from RC4.

## RC6 research validation
Run `python -m benchmarks.run_rc6` for the matched-world internal ablation and contamination audit. See `research/rc6-report.md` for related work, methods and limitations. `sde.splits.disjoint_splits(300)` creates exact mathematical law-disjoint seed groups; do not expose evaluation seeds to agents. This is not a semantic deduplication guarantee. No external model or competitor was benchmarked.
