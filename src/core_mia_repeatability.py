"""Auxiliary-only calibration and fixed-bank target-seed comparisons.

Additive helpers: the original five attacks and their recorded cutoffs are not
modified. There is no import-time fitting, training, or target querying.
"""
import math

import numpy as np
import pandas as pd
from scipy.special import expit, log_ndtr
from sklearn.ensemble import IsolationForest

from .core_same_year_mia import _binomial_wilson
from .same_year_mia import score_metrics, validation_thresholds


ONE_SIDED = 'offline_one_sided'
ONE_SIDED_COLUMN = 'offline_one_sided_logcdf'


def one_sided_out_score(margins, centers, scale):
    """Log Gaussian CDF: larger true-class margin means stronger IN evidence.

    With one pooled positive scale, this is a monotone transform of the existing
    difficulty margin: it adds direction-correct interpretation, not new ranking
    information or candidate-specific variance estimation. log_ndtr avoids CDF
    rounding to one in the high-confidence tail.
    """
    margins, centers = np.asarray(margins, dtype=float), np.asarray(centers, dtype=float)
    if (margins.shape != centers.shape or not np.isfinite(margins).all()
            or not np.isfinite(centers).all() or not math.isfinite(scale) or scale <= 0):
        raise ValueError('Require aligned finite margins/centers and a positive finite OUT scale.')
    return log_ndtr((margins-centers)/scale)


def auxiliary_validation_scores(attacks):
    """Read only validation rows; use already-fitted classifiers and OUT scale."""
    frames = {}
    for method, key in [('paper_rf', 'paper'), ('rich_rf', 'rich')]:
        fitted = attacks[key]
        frame = fitted['splits']['validation'].copy()
        classifier = fitted['classifier']
        column = attacks['methods'][method]['score_column']
        frame[column] = classifier.predict_proba(frame[list(classifier.feature_names_in_)])[:, 1]
        frames[method] = frame
    frame = frames['paper_rf'].copy()
    frame[attacks['methods']['negative_loss']['score_column']] = -frame.cross_entropy
    frames['negative_loss'] = frame
    for method in ['difficulty_margin', 'offline_lira']:
        frames[method] = attacks['offline_splits']['validation'].copy()
    one = frames['difficulty_margin'].copy()
    # Use the already leave-query-model-out centered margin. The shared scale
    # was fitted on auxiliary attack-TRAIN OUT observations in the base study.
    one[ONE_SIDED_COLUMN] = one_sided_out_score(one.difficulty_margin_score,
        np.zeros(len(one)), attacks['offline']['scale'])
    frames[ONE_SIDED] = one
    validation_ids = set(attacks['role_ids']['validation'])
    for method, part in frames.items():
        if not set(part.record_id) <= validation_ids:
            raise ValueError(f'{method} calibration contains non-validation IDs.')
        if part.duplicated(['reference_index', 'record_id']).any():
            raise ValueError('Duplicate pseudo-target observations in calibration.')
    return frames


def crossfit_validation_selection(bank, validation_ids, *, sizes=(100, 200), seed=42, progress=None):
    """Fix auxiliary rankings without membership labels or query-model outputs.

    For each attacked shadow j, fit the selection detector on auxiliary pool
    response vectors from all OTHER references. Rank unique validation IDs,
    then keep the same tail fractions as top-100/top-200 target selection.
    Auxiliary pool responses may have IN/validation/OUT exposure; candidate
    responses are all OUT. The 19-vs-20 dimensional ranking/exposure difference
    remains an explicitly reported limitation, not solved by cross-fitting.
    """
    values = np.asarray(bank['auxiliary_margins'], dtype=float)
    pool_ids = pd.Index(bank['pool'].index)
    ids = pd.Index(sorted(validation_ids))
    positions = pool_ids.get_indexer(ids)
    population = len(bank['candidates'])
    if (values.ndim != 2 or values.shape[0] < 4 or values.shape[1] != len(pool_ids)
            or not pool_ids.is_unique or not len(ids) or (positions < 0).any()
            or not np.isfinite(values).all() or not sizes
            or len(set(sizes)) != len(sizes)
            or any(type(size) is not int or not 0 < size < population for size in sizes)):
        raise ValueError('Invalid auxiliary reference matrix, validation IDs or selected sizes.')
    probabilities = expit(values.T).astype(np.float32)
    pieces = []
    for query_index in range(values.shape[0]):
        if progress:
            progress(f'Selection calibration: excluding reference {query_index+1}/{len(values)}')
        features = np.arange(values.shape[0]) != query_index
        detector = IsolationForest(n_estimators=100, max_samples=min(256, len(pool_ids)),
            contamination='auto', random_state=seed, n_jobs=2)
        detector.fit(probabilities[:, features])
        anomaly = -detector.score_samples(probabilities[positions][:, features])
        ranked = pd.DataFrame(dict(record_id=ids, selection_anomaly=anomaly))
        ranked = ranked.sort_values(['selection_anomaly', 'record_id'],
            ascending=[False, True], kind='stable')
        ranked['selection_rank'] = np.arange(1, len(ranked)+1)
        ranked['reference_index'] = query_index
        for size in sizes:
            tail_count = max(1, math.ceil(len(ids)*size/population))
            ranked[f'top_{size}'] = ranked.selection_rank <= tail_count
        pieces.append(ranked)
    return pd.concat(pieces, ignore_index=True)


def prepare_repeatability_calibration(bank, attacks, *, sizes=(100, 200), seed=42,
                                     minimum_class_support=5, progress=None):
    """Freeze global controls and selected-only auxiliary validation cutoffs.

    Conditional cutoffs require at least five distinct member IDs AND five
    distinct nonmember IDs. Insufficient cells remain unavailable; do not fall
    back silently or choose settings using target membership labels.
    """
    if type(minimum_class_support) is not int or minimum_class_support < 2:
        raise ValueError('Require at least two unique IDs per calibration class.')
    frames = auxiliary_validation_scores(attacks)
    methods = {name: dict(config) for name, config in attacks['methods'].items()}
    threshold, low = validation_thresholds(frames[ONE_SIDED], ONE_SIDED_COLUMN)
    methods[ONE_SIDED] = dict(score_column=ONE_SIDED_COLUMN,
        threshold=threshold, low_fpr_threshold=low)
    selection = crossfit_validation_selection(bank, attacks['role_ids']['validation'],
        sizes=sizes, seed=seed, progress=progress)
    rows = []
    for name in ['all_candidates'] + [f'top_{size}' for size in sizes]:
        for method, config in methods.items():
            for family in (['global'] if name == 'all_candidates' else ['global', 'selected_validation']):
                frame = frames[method]
                if family == 'selected_validation':
                    selected_ids = selection.loc[selection[name], ['reference_index', 'record_id']]
                    frame = frame.merge(selected_ids, on=['reference_index', 'record_id'],
                        how='inner', validate='one_to_one')
                member = frame.membership.eq(1)
                unique_in = frame.loc[member, 'record_id'].nunique()
                unique_out = frame.loc[~member, 'record_id'].nunique()
                status = 'available'
                if family == 'global':
                    accuracy, low_fpr = config['threshold'], config['low_fpr_threshold']
                elif min(unique_in, unique_out) < minimum_class_support:
                    accuracy = low_fpr = float('nan')
                    status = 'insufficient_unique_validation_class_support'
                else:
                    accuracy, low_fpr = validation_thresholds(frame, config['score_column'])
                rows.append(dict(selection=name, method=method, calibration=family,
                    score_column=config['score_column'], threshold=accuracy, low_fpr_threshold=low_fpr,
                    calibration_status=status, validation_observations=len(frame),
                    validation_members=int(member.sum()), validation_nonmembers=int((~member).sum()),
                    unique_member_ids=unique_in, unique_nonmember_ids=unique_out,
                    empirical_fpr_step=1/int((~member).sum()) if (~member).any() else np.nan,
                    unique_nonmembers_below_100=unique_out < 100))
    return dict(methods=methods, thresholds=pd.DataFrame(rows), selection=selection,
        scale=attacks['offline']['scale'], sizes=tuple(sizes))


def attach_one_sided_target(scored, calibration):
    """Preserve existing scores; append the one-sided control only."""
    frame = scored.copy()
    frame[ONE_SIDED_COLUMN] = one_sided_out_score(
        frame.class_scaled_logit, frame.out_center, calibration['scale'])
    return frame


def evaluate_repeatability_target(scored, ranking, calibration, *, target_seed):
    """Use fixed ranking and cutoffs; target labels are evaluation inputs only."""
    if (not scored.index.is_unique or not ranking.index.is_unique
            or set(scored.index) != set(ranking.index)
            or not np.array_equal(ranking.selection_rank, np.arange(1, len(ranking)+1))):
        raise ValueError('Fixed ranking must cover exactly the scored target candidates.')
    frame = attach_one_sided_target(scored, calibration)
    result = []
    for config in calibration['thresholds'].to_dict('records'):
        name = config['selection']
        count = len(ranking) if name == 'all_candidates' else int(name.removeprefix('top_'))
        subset = frame.loc[ranking.index[:count]]
        for cutoff, key in [('accuracy', 'threshold'), ('low_fpr', 'low_fpr_threshold')]:
            row = dict(target_seed=target_seed, selection=name, method=config['method'],
                calibration=config['calibration'], cutoff=cutoff,
                calibration_status=config['calibration_status'], selection_coverage=count/len(ranking),
                validation_observations=config['validation_observations'],
                validation_unique_members=config['unique_member_ids'],
                validation_unique_nonmembers=config['unique_nonmember_ids'],
                unique_validation_nonmembers_below_100=config['unique_nonmembers_below_100'])
            if config['calibration_status'] != 'available':
                row.update(records=count, members=int(subset.membership.eq(1).sum()),
                    nonmembers=int(subset.membership.eq(0).sum()), threshold=np.nan,
                    accuracy=np.nan, balanced_accuracy=np.nan, roc_auc=np.nan,
                    precision=np.nan, recall=np.nan, fpr=np.nan,
                    metric_status='not_evaluated_insufficient_calibration_support')
            else:
                metrics = score_metrics(subset.membership, subset[config['score_column']], threshold=config[key])
                tp, fp, fn, tn = (metrics[name] for name in ['tp', 'fp', 'fn', 'tn'])
                claims = tp+fp
                lower, upper = _binomial_wilson(tp, claims)
                row.update(metrics, predicted_members=claims,
                    precision=tp/claims if claims else np.nan,
                    recall=tp/(tp+fn) if tp+fn else np.nan,
                    fpr=fp/(fp+tn) if fp+tn else np.nan,
                    precision_ci95_low=lower, precision_ci95_high=upper,
                    precision_status='defined' if claims else 'no_positive_predictions')
            result.append(row)
    return frame, pd.DataFrame(result)


def summarize_target_seeds(metrics):
    """Across-training-seed SD is descriptive, not an independent-data CI."""
    keys = ['selection', 'method', 'calibration', 'cutoff']
    if metrics.duplicated(keys+['target_seed']).any():
        raise ValueError('Each target seed must have one result per comparison.')
    values = ['accuracy', 'balanced_accuracy', 'roc_auc', 'precision', 'recall', 'fpr']
    grouped = metrics.groupby(keys, dropna=False)
    summary = grouped[values].agg(['mean', 'std', 'min', 'max', 'count'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary['target_seed_count'] = grouped.target_seed.nunique()
    return summary.reset_index()
