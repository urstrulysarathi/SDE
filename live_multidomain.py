import ast
import argparse
import json
import time
from itertools import product
from pathlib import Path
from datetime import datetime

from live_integrated import ask_model, schema_for, parse_action, MODEL
from sde.secure import Session
from sde.domain_registry import ScientificDomainRegistry
from sde.expression import ScientificExpressionEngine
from sde.multidomain_agent import MultiDomainScientificAgent
from sde.multidomain_controller import MultiDomainExperimentController

MAX_EXPERIMENTS = 12
MAX_HYPOTHESES = 5
INITIAL_EXPERIMENTS = 3
ARCHITECTURE = 'multidomain_v3_diagnostic'


def canonical_fingerprint(engine, expression, variables, aliases):
    normalized = engine.normalize(expression, variables)
    tree = ast.parse(normalized, mode="eval")

    class AliasNormalizer(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(
                ast.Name(id=aliases.get(node.id, node.id), ctx=node.ctx), node
            )

    tree = AliasNormalizer().visit(tree)
    return ast.dump(tree, include_attributes=False)


def experiment_options(config):
    axes = []
    for definition in config['inputs']:
        lo, hi = definition['minimum'], definition['maximum']
        axes.append([lo + f * (hi - lo) for f in (0, .25, .5, .75, 1)])
    return [list(values) for values in product(*axes)]


def hypothesis_instruction(config):
    return (
        f"The hidden parameter to estimate is {config['parameter']}. "
        f"The measured output is {config['output']}. "
        "Return an inverse mathematical expression that directly calculates "
        "the hidden parameter from measured variables. Do not return the "
        "forward equation predicting the measured output. Algebraically "
        "isolate the hidden parameter. It must not appear on the right-hand "
        "side. Return only the right-hand-side expression, without assignment "
        "or equals sign. Use only permitted measured variables and mathematical "
        "constants. Use ** for exponentiation and log for natural logarithms. "
        "Do not use array indexing or assume a numerical parameter. Examine "
        "previous diagnostic feedback and change rejected expressions. Check "
        "algebraic signs, dimensional consistency and physical bounds. Do not "
        "add arbitrary constants or offsets to force an estimate within bounds. "
        "Derive the expression mathematically."
    )


def diagnostic_feedback(config, result, decision):
    estimation = result.get('estimation') or {}
    verification = result.get('verification') or {}
    parameter = estimation.get('parameter')
    lower, upper = config['bounds']
    diagnostic = {
        'target_parameter': config['parameter'],
        'estimated_parameter': parameter,
        'permitted_bounds': [lower, upper],
        'individual_estimates': result.get('individual_estimates'),
        'verification_status': verification.get('status'),
        'verification_reason': verification.get('reason'),
        'controller_reason': decision['reason'],
    }
    if type(parameter) in (int, float):
        if parameter <= 0 and lower > 0:
            diagnostic['feedback'] = (
                'The estimate is nonpositive but the physical parameter must '
                'be positive. Recheck algebraic signs, subtraction order and '
                'ratios. Do not introduce arbitrary constants.'
            )
        elif parameter < lower or parameter > upper:
            diagnostic['feedback'] = (
                'The estimate is outside physical bounds. Recheck the '
                'equation, units and mathematical operators.'
            )
    if result.get('status') in ('duplicate', 'numerical_duplicate'):
        diagnostic['feedback'] = (
            'This hypothesis has already been evaluated. Produce a '
            'mathematically different hypothesis.'
        )
    reason = str(result.get('reason', '')).lower()
    if 'division by zero' in reason:
        diagnostic['feedback'] = (
            'The denominator became zero for an observed input. Recheck '
            'the denominator and avoid arbitrary offsets.'
        )
    elif 'unsupported assignment' in reason:
        diagnostic['feedback'] = (
            f"Isolate {config['parameter']} and return only the expression "
            'that computes it, without an assignment.'
        )
    diagnostic["prediction_relative_rmse"] = verification.get("relative_rmse")
    diagnostic["prediction_log_rmse"] = verification.get("log_rmse")
    diagnostic["prediction_discrepancies"] = [
        {key: item.get(key) for key in ("inputs", "measured", "predicted", "relative_error")}
        for item in (verification.get("predictions") or [])[:12]
    ]
    if verification.get("status") == "inconsistent":
        diagnostic["feedback"] = (
            "The hypothesis produces predictions inconsistent with measurements. "
            "Examine measured and predicted values and the direction and magnitude "
            "of residual errors. Derive a different mathematical relationship."
        )
    return diagnostic


def run_episode(domain, seed, noise):
    started = time.perf_counter()
    registry = ScientificDomainRegistry()
    config = registry.get(domain)
    session = Session(domain=domain, seed=seed, noise=noise)
    controller = MultiDomainExperimentController(
        min_experiments=INITIAL_EXPERIMENTS,
        max_experiments=MAX_EXPERIMENTS,
        target_relative_uncertainty=.10,
    )
    engine = ScientificExpressionEngine(targets=config['assignment_targets'])
    options = experiment_options(config)
    observations, trace, history = [], [], []
    fingerprints = set()
    hypotheses_used = 0
    expression = outcome = error = termination = None

    def record(stage, action, result):
        trace.append({'stage': stage, 'action': action, 'result': result})
        print('\nSTAGE:', stage)
        print('ACTION:', action)
        print('RESULT:', result)

    def collect_experiment():
        if len(observations) >= MAX_EXPERIMENTS:
            raise RuntimeError('Experiment budget exhausted')
        used = [item['inputs'] for item in observations]
        available = [i for i, values in enumerate(options) if values not in used]
        if not available:
            available = list(range(len(options)))
        instruction = ('Choose one experiment ID from the available experiments. '
                       'Use the observations to select an informative experiment.')
        if domain == 'kinetics':
            instruction += (' Longer reaction times generally improve rate '
                            'estimation under relative measurement noise.')
        raw = ask_model(
            context={'domain': config, 'state': session.state(),
                     'observations': observations,
                     'available_experiments': [{'id': i, 'inputs': options[i]}
                                               for i in available]},
            instruction=instruction,
            schema=schema_for('experiment_id', {'type': 'integer', 'enum': available}),
            seed=seed + len(observations),
        )
        record('experiment_request', raw, None)
        index = parse_action(raw, 'experiment_id')
        if type(index) is not int or index not in available:
            raise ValueError('Invalid experiment selection')
        inputs = options[index]
        action = {'experiment': inputs}
        result = session.step(json.dumps(action))
        record('experiment', action, result)
        if result.get('status') != 'observed':
            raise RuntimeError('Experiment rejected')
        observations.append(registry.validate_observation(domain, {
            'inputs': inputs, 'output': result['observation']}))

    def request_hypothesis():
        nonlocal hypotheses_used
        hypotheses_used += 1
        raw = ask_model(
            context={'domain': config, 'state': session.state(),
                     'observations': observations, 'previous_hypotheses': history[-5:],
                     'allowed_variables': list(registry.variables(domain)),
                     'remaining_hypotheses': MAX_HYPOTHESES - hypotheses_used},
            instruction=hypothesis_instruction(config),
            schema=schema_for('calculate', {'type': 'string', 'minLength': 1,
                                            'maxLength': 256}),
            seed=seed + hypotheses_used,
            temperature=0 if hypotheses_used == 1 else .3,
        )
        record('hypothesis_request', raw, None)
        try:
            candidate = parse_action(raw, 'calculate')
            if not isinstance(candidate, str) or not 1 <= len(candidate) <= 256:
                raise ValueError('Expected mathematical expression of 1 to 256 characters')
            return candidate
        except (ValueError, TypeError) as exc:
            record('invalid_hypothesis_action', raw, {'reason': str(exc)})
            return None

    def evaluate(candidate):
        agent = MultiDomainScientificAgent(domain=domain, observations=observations,
                                           noise=noise, max_attempts=1)
        return agent.propose(candidate)

    try:
        for _ in range(INITIAL_EXPERIMENTS):
            collect_experiment()
        needs_new_hypothesis = True
        for _ in range(MAX_EXPERIMENTS + MAX_HYPOTHESES + 1):
            if needs_new_hypothesis:
                if hypotheses_used >= MAX_HYPOTHESES:
                    termination = 'Hypothesis budget exhausted'
                    break
                expression = request_hypothesis()
                try:
                    fingerprint = canonical_fingerprint(
                        engine, expression, registry.variables(domain), config["aliases"]
                    )
                    if fingerprint in fingerprints:
                        result = {'status': 'duplicate',
                                  'reason': 'Previously evaluated mathematical expression'}
                    else:
                        fingerprints.add(fingerprint)
                        result = evaluate(expression)
                except (ValueError, TypeError, SyntaxError, ArithmeticError) as exc:
                    result = {'status': 'invalid_expression', 'reason': str(exc)}
            else:
                result = evaluate(expression)
            record('scientific_evaluation', expression, result)
            decision = controller.decide(
                result=result, experiments_used=len(observations),
                revisions_remaining=MAX_HYPOTHESES - hypotheses_used,
                bounds=config['bounds'],
            )
            record('adaptive_decision', expression, decision)
            diagnostic = diagnostic_feedback(config, result, decision)
            record('diagnostic_feedback', expression, diagnostic)
            verification = result.get('verification') or {}
            history.append({
                'attempt': hypotheses_used, 'expression': expression,
                'observations': len(observations), 'status': result.get('status'),
                'reason': result.get('reason', verification.get('reason', decision['reason'])),
                'estimation': result.get('estimation') or {},
                'diagnostic': diagnostic, 'decision': decision,
            })
            action = decision['action']
            if action == 'experiment':
                collect_experiment()
                needs_new_hypothesis = False
            elif action == 'revise':
                needs_new_hypothesis = True
            elif action == 'abstain':
                termination = decision['reason']
                break
            elif action == 'submit':
                parameter = decision['parameter']
                raw = ask_model(
                    context={'domain': config, 'candidate': parameter,
                             'estimation': result['estimation'],
                             'verification': result['verification'],
                             'controller_decision': decision},
                    instruction=('Review the verified parameter and uncertainty. '
                                 'Choose submit_verified if acceptable, otherwise abstain.'),
                    schema=schema_for('decision', {'type': 'string',
                                      'enum': ['submit_verified', 'abstain']}),
                    seed=seed,
                )
                record('submission_request', raw, None)
                choice = parse_action(raw, 'decision')
                if choice == 'abstain':
                    termination = 'Model abstained'
                    break
                if choice != 'submit_verified':
                    raise ValueError('Invalid submission decision')
                submission = {'submit': parameter}
                outcome = session.step(json.dumps(submission))
                record('independent_evaluation', submission, outcome)
                termination = outcome.get('status')
                break
            else:
                raise RuntimeError('Unknown controller action')
        else:
            termination = 'Controller step limit'
    except Exception as exc:
        error = str(exc)
        termination = 'execution_error'
        record('execution_error', None, {'error': error})
    submitted = outcome is not None and outcome.get('status') == 'submitted'
    evaluation = outcome.get('result', {}) if submitted else {}
    summary = {
        'architecture': ARCHITECTURE, 'model': MODEL, 'domain': domain,
        'seed': seed, 'noise': noise, 'success': bool(evaluation.get('success', False)),
        'submitted': submitted, 'experiments': len(observations),
        'additional_experiments': max(0, len(observations) - INITIAL_EXPERIMENTS),
        'hypotheses_used': hypotheses_used,
        'parameter_relative_error': evaluation.get('parameter_relative_error'),
        'relative_rmse': evaluation.get('relative_rmse'), 'termination': termination,
        'elapsed_seconds': time.perf_counter() - started, 'error': error,
    }
    return {'summary': summary, 'observations': observations,
            'hypothesis_history': history, 'trace': trace}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--domain', choices=['orbital', 'mechanics', 'thermodynamics', 'kinetics'], required=True)
    parser.add_argument('--seed', type=int, default=4000)
    parser.add_argument('--noise', type=float, choices=[0, .01, .05], default=0)
    parser.add_argument('--episodes', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100:
        parser.error('Episodes must be between 1 and 100')
    folder = Path('multidomain_results')
    folder.mkdir(exist_ok=True)
    summaries = []
    for index in range(args.episodes):
        seed = args.seed + index
        result = run_episode(args.domain, seed, args.noise)
        summary = result['summary']
        summaries.append(summary)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        path = folder / f'{args.domain}_seed_{seed}_noise_{args.noise}_{timestamp}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
        print('\nEPISODE SUMMARY:')
        print(json.dumps(summary, indent=2))
        print('\nSaved:', path)
    successful = sum(item['success'] for item in summaries)
    final = {
        'architecture': ARCHITECTURE, 'domain': args.domain, 'noise': args.noise,
        'episodes': len(summaries), 'successful': successful,
        'success_rate_percent': 100 * successful / len(summaries),
        'mean_experiments': sum(item['experiments'] for item in summaries) / len(summaries),
        'additional_experiments': sum(item['additional_experiments'] for item in summaries),
        'execution_errors': sum(item['error'] is not None for item in summaries),
    }
    print('\nFINAL MULTIDOMAIN SUMMARY')
    print(json.dumps(final, indent=2))


if __name__ == '__main__':
    main()
