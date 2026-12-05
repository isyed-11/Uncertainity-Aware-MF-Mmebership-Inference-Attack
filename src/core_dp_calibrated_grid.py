"""Complete-feature DP targets against a frozen same-year calibrated attacker.

No training, queries, file I/O or Opacus loading occurs at import time. Result
bundles contain research metrics/history only, never fitted model checkpoints.
"""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import numpy as np
import pandas as pd

from .core_mia_repeatability import evaluate_repeatability_target
from .core_same_year_mia import score_core_target
from .dp_experiment import train_dp_study_target
from .paper_attack_features import make_probability_oracle
from .training import evaluate_model


def grid_conditions(epsilons, deltas, *, train_size):
    """One matched control and a Cartesian grid; delta is not a seed repeat."""
    epsilons, deltas = tuple(epsilons), tuple(deltas)
    if (type(train_size) is not int or train_size < 2 or not epsilons or not deltas
            or len(set(epsilons)) != len(epsilons) or len(set(deltas)) != len(deltas)
            or any(not math.isfinite(e) or e <= 0 for e in epsilons)
            or any(not math.isfinite(d) or not 0 < d < 1/train_size for d in deltas)):
        raise ValueError('Use distinct finite positive epsilons and deltas strictly below 1/train_size.')
    conditions = [dict(condition='non_private', epsilon=None, delta=None)]
    for delta in deltas:
        for epsilon in epsilons:
            # Use round-trip float strings to avoid collisions for distinct budgets.
            token = lambda value: repr(float(value)).replace('.', 'p').replace('-', 'm').replace('+', '')
            key = f'eps_{token(epsilon)}_delta_{token(delta)}'
            conditions.append(dict(condition=key, epsilon=float(epsilon), delta=float(delta)))
    return conditions


def check_privacy_metadata(condition, metadata):
    """Reject absent, mismatched or over-budget fixed-schedule accounting."""
    private = condition['epsilon'] is not None
    if bool(metadata['private']) != private:
        raise ValueError('Returned privacy mode differs from the requested condition.')
    if not private:
        return
    epsilon, delta = condition['epsilon'], condition['delta']
    if metadata['epsilon_requested'] != epsilon or metadata['delta'] != delta:
        raise ValueError('Returned epsilon/delta differs from the requested grid cell.')
    planned, stopped = metadata['epsilon_fixed_schedule_bound'], metadata['epsilon_at_stop_diagnostic']
    if (not math.isfinite(planned) or not 0 <= planned <= epsilon+1e-6
            or not math.isfinite(stopped) or not 0 <= stopped <= planned+1e-6
            or not metadata['strict_accounting']):
        raise ValueError('Private condition lacks a valid conservative fixed-schedule bound.')


def run_calibrated_dp_condition(condition, preprocessor, arrays, partitions,
                                bank, attacks, ranking, calibration, train_config, *,
                                control_delta=1e-6, walk_config=None, progress=None):
    """Train one target, then evaluate all frozen attacks/selections unchanged."""
    started = time.monotonic()
    name = condition['condition']
    if progress:
        progress(f'{name}: training with public-validation early stopping')
    model, history, metadata = train_dp_study_target(
        arrays['train']['X'], arrays['train']['y'],
        arrays['validation']['X'], arrays['validation']['y'],
        epsilon=condition['epsilon'], delta=condition['delta'] or control_delta,
        progress=progress, **train_config)
    check_privacy_metadata(condition, metadata)
    income = {role: evaluate_model(model, arrays[role]['X'], arrays[role]['y'])
              for role in ['train', 'validation', 'test']}
    if progress:
        progress(f'{name}: querying frozen complete-feature attacks')
    query = make_probability_oracle(model, preprocessor, schema='acs')
    scored, _, audit = score_core_target(query, bank, attacks,
        set(partitions['mia_members'].index), walk_config=walk_config)
    _, metrics = evaluate_repeatability_target(scored, ranking, calibration,
        target_seed=train_config['seed'])
    context = dict(condition=name, private=condition['epsilon'] is not None,
        epsilon_requested=condition['epsilon'], delta=condition['delta'],
        epsilon_fixed_schedule_bound=metadata['epsilon_fixed_schedule_bound'],
        epsilon_at_stop_diagnostic=metadata['epsilon_at_stop_diagnostic'])
    for column, value in context.items():
        metrics[column] = value
    income_row = dict(context, target_seed=train_config['seed'],
        target_train_accuracy=income['train']['accuracy'],
        target_validation_accuracy=income['validation']['accuracy'],
        target_test_accuracy=income['test']['accuracy'],
        target_test_auc=income['test']['roc_auc'], target_test_log_loss=income['test']['log_loss'],
        train_test_gap_pp=100*(income['train']['accuracy']-income['test']['accuracy']),
        validation_minus_train_loss=income['validation']['log_loss']-income['train']['log_loss'],
        epochs_run=metadata['epochs_run'], returned_epoch=metadata['returned_epoch'],
        noise_multiplier=metadata['noise_multiplier'],
        training_seconds=metadata['training_seconds'], condition_seconds=time.monotonic()-started)
    # Local scores/models are deliberately not returned or written to disk.
    return dict(income=pd.DataFrame([income_row]), attacks=metrics,
        history=pd.DataFrame(history), metadata=metadata, query_audit=audit)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    payload = json.dumps(json_safe(value), indent=2, allow_nan=False)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                            prefix='.pending-', suffix='.json', delete=False) as temporary:
        temporary.write(payload)
        pending = Path(temporary.name)
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def save_condition_bundle(root, condition, signature, result):
    """Publish a completed result directory atomically; never overwrite a run."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / condition['condition']
    if destination.exists():
        raise FileExistsError(f'Completed result already exists: {destination}')
    with TemporaryDirectory(prefix='.pending-', dir=root) as temporary:
        bundle = Path(temporary)/'result'
        bundle.mkdir()
        result['income'].to_csv(bundle/'target_income_metrics.csv', index=False)
        result['attacks'].to_csv(bundle/'membership_metrics.csv', index=False)
        result['history'].to_csv(bundle/'public_validation_history.csv', index=False)
        write_json(bundle/'completed.json', dict(execution_status='complete',
            condition=condition, signature=signature, training_metadata=result['metadata'],
            target_query_audit=result['query_audit']))
        bundle.rename(destination)


def load_completed_bundle(root, condition, signature):
    """Resume aggregate results only; interrupted training is restarted fresh."""
    destination = Path(root)/condition['condition']
    if not destination.exists():
        return None
    manifest = json.loads((destination/'completed.json').read_text(encoding='utf-8'))
    if (manifest.get('execution_status') != 'complete' or manifest.get('signature') != signature
            or manifest.get('condition') != condition):
        raise ValueError(f'Result settings/data/attacker mismatch: {destination}; use another run directory.')
    check_privacy_metadata(condition, manifest['training_metadata'])
    income = pd.read_csv(destination/'target_income_metrics.csv')
    attacks = pd.read_csv(destination/'membership_metrics.csv')
    if (len(income) != 1 or attacks.empty
            or not income.condition.eq(condition['condition']).all()
            or not attacks.condition.eq(condition['condition']).all()):
        raise ValueError(f'Invalid completed result tables: {destination}')
    return dict(income=income, attacks=attacks)
