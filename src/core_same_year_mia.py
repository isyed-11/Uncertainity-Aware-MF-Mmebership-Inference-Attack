"""Same-year core-nine reference attacks; no import-time fitting or queries.

Only class-probability APIs supply attack signals. Offline OUT calibration is
an adaptation of LiRA, not online IN/OUT LiRA or a guarantee of attack power.
"""
import gc
import math

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.ensemble import IsolationForest

from .core_data import CORE_FEATURES, build_core_preprocessor
from .data import TARGET
from .membership_attack import PAPER_FEATURES, train_membership_classifier
from .notebook_output import quiet_output
from .paper_attack_features import (
    collect_shadow_paper_features, extract_paper_features,
    make_probability_oracle, probability_attack_features,
)
from .same_year_mia import (
    RICH_FEATURES, disjoint_same_year_pool, exact_outlier_mask, fit_rich_attack,
    fit_offline_calibration, gaussian_out_score, generalization_row,
    score_metrics, subgroup_metrics, validation_thresholds,
)
from .shadow_models import membership_features, train_shadow_model


METHOD_COLUMNS = {
    'paper_rf': 'paper_rf_score', 'rich_rf': 'rich_rf_score',
    'negative_loss': 'negative_loss_score',
    'difficulty_margin': 'difficulty_margin_score',
    'offline_lira': 'offline_lira_score',
}


def query_core_outputs(query, frame, *, batch_size=1024):
    """Full output vector and label-aware features, using probability queries only.

    Predictor selection happens before the API call; evaluation annotations,
    income labels and IDs are never input columns. Clipping matches the existing
    probability attack (1e-12); raw target logits/weights are not read.
    """
    if frame.empty or not frame.index.is_unique or type(batch_size) is not int or batch_size < 1:
        raise ValueError('Require unique nonempty candidates and a positive batch size.')
    parts = []
    for start in range(0, len(frame), batch_size):
        rows = frame.iloc[start:start + batch_size]
        probabilities = np.asarray(query(rows[CORE_FEATURES]), dtype=float)
        labels = rows[TARGET].to_numpy(dtype=int)
        basic = membership_features(probabilities, labels)
        paper = probability_attack_features(probabilities, labels)
        result = basic.drop(columns='loss').copy()
        for column in paper:
            result[column] = paper[column].to_numpy()
        true_p = probabilities[np.arange(len(rows)), labels]
        other_p = probabilities[np.arange(len(rows)), 1-labels]
        result['modified_entropy'] = (-(1-true_p)*np.log(np.clip(true_p, 1e-12, 1))
            - other_p*np.log(np.clip(1-other_p, 1e-12, 1)))
        result.index = pd.Index(rows.index, name='record_id')
        parts.append(result[RICH_FEATURES])
    return pd.concat(parts)


def verify_core_recipe(preprocessor, metadata, config):
    if list(preprocessor.feature_names_in_) != CORE_FEATURES:
        raise ValueError('Use the declared nine-field preprocessing recipe.')
    if not config.get('early_stopping') or not config.get('restore_best'):
        raise ValueError('This study requires validation-loss early stopping and best-weight restoration.')
    for key, value in config.items():
        field = 'epochs_requested' if key == 'epochs' else key
        expected = list(value) if isinstance(value, tuple) else value
        actual = metadata.get(field)
        if isinstance(actual, tuple):
            actual = list(actual)
        if actual != expected:
            raise ValueError(f'Model recipe mismatch for {key}: {actual!r} != {expected!r}')


def build_core_reference_bank(source, target_partitions, train_config, *,
                              count=20, per_class=2000, walk_config=None,
                              seed=42, progress=None):
    """Fit/query/release same-year MLPs with the existing 40/20/40 shadow splits.

    Exclude ALL target training, validation, test and MIA records. Each shadow
    fits preprocessing on its own training rows, selects epochs on validation,
    and supplies 2,000 IN/2,000 strict test-OUT observations by default. Reference
    matrices retain no fitted models. Target candidates are OUT of every shadow.
    """
    if type(count) is not int or count < 4 or type(per_class) is not int or per_class < 2:
        raise ValueError('Require at least four references and two observations per membership class.')
    if not train_config.get('early_stopping') or not train_config.get('restore_best'):
        raise ValueError('Use the early-stopped target recipe for all reference MLPs.')
    if not source.index.astype(str).str.startswith('acs_2023_').all():
        raise ValueError('This study requires ACS 2023 source IDs.')
    pool, audit = disjoint_same_year_pool(source, target_partitions)
    candidates = pd.concat([target_partitions[name][CORE_FEATURES+[TARGET]]
        for name in ['mia_members', 'mia_nonmembers']]).sort_index()
    if not candidates.index.is_unique:
        raise ValueError('Target MIA member/nonmember IDs must be disjoint.')
    rows, margins, pure_out, target_margins = [], [], [], []
    histories, model_protocols, diagnostics, query_audits = {}, {}, [], {}
    pool_ids = pd.Index(pool.index)
    for index in range(count):
        name, model_seed = f'same_year_mlp_{index+1:02d}', seed+10*index
        if progress:
            progress(f'Same-year MLP {index+1}/{count}: seed {model_seed}')
        config = dict(train_config, seed=model_seed)
        with quiet_output():
            shadow = train_shadow_model(pool, 'mlp', seed=model_seed,
                parameters=config, schema='core_acs')
            verify_core_recipe(shadow['preprocessor'], shadow['metadata'], config)
            for ids in shadow['partition_ids'].values():
                if not set(ids) <= set(pool.index):
                    raise ValueError('Reference model includes a non-pool record.')
            queried, audits = collect_shadow_paper_features({name: shadow}, pool,
                per_class=per_class, config=walk_config, seed=seed,
                include_blind_walk=True, numeric_protocol=None)
            oracle = make_probability_oracle(shadow['model'], shadow['preprocessor'], schema='acs')
            full_outputs = query_core_outputs(oracle, pool)
            reference = query_core_outputs(oracle, candidates)
        enriched = full_outputs.loc[queried.record_id, RICH_FEATURES].reset_index()
        enriched['blind_walk'] = queried.blind_walk.to_numpy()
        enriched['membership'] = queried.membership.to_numpy(dtype=int)
        enriched['reference_index'], enriched['shadow_model'] = index, name
        if enriched.membership.value_counts().to_dict() != {0: per_class, 1: per_class}:
            raise ValueError('Each shadow must supply the declared equal IN/OUT sample counts.')
        rows.append(enriched)
        margins.append(full_outputs.class_scaled_logit.to_numpy())
        # Validation affects stopping and is never an OUT reference.
        pure_out.append(pool_ids.isin(shadow['partition_ids']['nonmembers']))
        target_margins.append(reference.class_scaled_logit.to_numpy())
        histories[name] = shadow['history']
        model_protocols[name] = dict(seed=model_seed, training=shadow['metadata'],
            partition_sizes={role: len(ids) for role, ids in shadow['partition_ids'].items()})
        diagnostics.append(dict(shadow_model=name, **generalization_row(shadow['metrics'])))
        query_audits[name] = audits[name]
        del shadow, oracle, full_outputs, reference, queried, enriched
        gc.collect()
    return dict(pool=pool, candidates=candidates, disjointness_audit=audit,
        shadow_rows=pd.concat(rows, ignore_index=True),
        auxiliary_margins=np.asarray(margins), pure_out_masks=np.asarray(pure_out),
        target_reference_margins=np.asarray(target_margins), histories=histories,
        model_protocols=model_protocols, shadow_generalization=pd.DataFrame(diagnostics),
        query_audits=query_audits)


def fit_core_attacks(bank, *, seed=42, minimum_out=3):
    """Five predeclared attacks; all fitting/calibration uses auxiliary IDs only."""
    rows = bank['shadow_rows']
    paper = train_membership_classifier(rows, seed=seed, algorithm='random_forest', feature_set='paper')
    rich = fit_rich_attack(rows, RICH_FEATURES+['blind_walk'], seed=seed)
    roles = {role: set(frame.record_id) for role, frame in paper['splits'].items()}
    for role, frame in rich['splits'].items():
        if set(frame.record_id) != roles[role]:
            raise ValueError('Paper and rich RF must share the exact attack record roles.')
    offline = fit_offline_calibration(bank['auxiliary_margins'], bank['pure_out_masks'],
        rows, roles, bank['pool'].index, minimum_out=minimum_out)
    methods = {
        'paper_rf': dict(score_column=METHOD_COLUMNS['paper_rf'],
            threshold=paper['accuracy_threshold'], low_fpr_threshold=paper['low_fpr_threshold']),
        'rich_rf': dict(score_column=METHOD_COLUMNS['rich_rf'],
            threshold=rich['accuracy_threshold'], low_fpr_threshold=rich['low_fpr_threshold']),
    }
    loss_splits = {role: frame.assign(negative_loss_score=-frame.cross_entropy)
                   for role, frame in paper['splits'].items()}
    threshold, low = validation_thresholds(loss_splits['validation'], 'negative_loss_score')
    methods['negative_loss'] = dict(score_column=METHOD_COLUMNS['negative_loss'],
        threshold=threshold, low_fpr_threshold=low)
    offline_splits = {}
    for role, frame in offline['splits'].items():
        frame = frame.copy()
        positions = bank['pool'].index.get_indexer(frame.record_id)
        query_index = frame.reference_index.to_numpy(dtype=int)
        frame['difficulty_margin_score'] = bank['auxiliary_margins'][query_index, positions]-frame.out_center
        offline_splits[role] = frame
    threshold, low = validation_thresholds(offline_splits['validation'], 'difficulty_margin_score')
    methods['difficulty_margin'] = dict(score_column=METHOD_COLUMNS['difficulty_margin'],
        threshold=threshold, low_fpr_threshold=low)
    methods['offline_lira'] = dict(score_column=METHOD_COLUMNS['offline_lira'],
        threshold=offline['accuracy_threshold'], low_fpr_threshold=offline['low_fpr_threshold'])
    auxiliary_rows = []
    for role in ['train', 'validation', 'test']:
        for method in ['paper_rf', 'rich_rf']:
            fitted = paper if method == 'paper_rf' else rich
            auxiliary_rows.append(dict(method=method, role=role, **fitted['metrics'][role]))
        for method, frame in [('negative_loss', loss_splits[role]),
                              ('difficulty_margin', offline_splits[role]),
                              ('offline_lira', offline_splits[role])]:
            config = methods[method]
            auxiliary_rows.append(dict(method=method, role=role, **score_metrics(
                frame.membership, frame[config['score_column']], threshold=config['threshold'],
                low_fpr_threshold=config['low_fpr_threshold'])))
    return dict(paper=paper, rich=rich, offline=offline, offline_splits=offline_splits,
        role_ids=roles, methods=methods, auxiliary_metrics=pd.DataFrame(auxiliary_rows))


def score_core_target(query, bank, attacks, member_ids, *, walk_config=None):
    """Query fixed candidates and attach evaluation memberships AFTER inference."""
    candidates = bank['candidates']
    if not set(member_ids) or not set(member_ids) < set(candidates.index):
        raise ValueError('Require nonempty member and nonmember target groups.')
    with quiet_output():
        outputs = query_core_outputs(query, candidates)
        walked, audit = extract_paper_features(query, candidates[CORE_FEATURES],
            candidates[TARGET].to_numpy(), config=walk_config,
            include_blind_walk=True, numeric_protocol=None)
    scored = outputs.copy()
    scored['blind_walk'] = walked.blind_walk.to_numpy()
    for method in ['paper_rf', 'rich_rf']:
        fitted = attacks['paper'] if method == 'paper_rf' else attacks['rich']
        classifier = fitted['classifier']
        scored[METHOD_COLUMNS[method]] = classifier.predict_proba(scored[list(classifier.feature_names_in_)])[:, 1]
    scored['negative_loss_score'] = -scored.cross_entropy
    centers = np.median(bank['target_reference_margins'], axis=0)
    scored['out_center'] = centers
    scored['difficulty_margin_score'] = scored.class_scaled_logit-centers
    scored['offline_lira_score'] = gaussian_out_score(scored.class_scaled_logit.to_numpy(),
        centers, attacks['offline']['scale'])
    scored['membership'] = scored.index.isin(member_ids).astype(int)
    metrics = [dict(method=method, **score_metrics(scored.membership, scored[config['score_column']],
        threshold=config['threshold'], low_fpr_threshold=config['low_fpr_threshold']))
        for method, config in attacks['methods'].items()]
    return scored, pd.DataFrame(metrics), audit


def fit_core_outliers(pool, candidates, *, seed=42):
    """Fit on disjoint auxiliary rows; select exactly the most anomalous 5%."""
    if set(pool.index) & set(candidates.index):
        raise ValueError('Outlier fitting pool must exclude target candidates.')
    processor = build_core_preprocessor()
    values = sparse.csc_matrix(processor.fit_transform(pool[CORE_FEATURES]), dtype=np.float32)
    detector = IsolationForest(n_estimators=100, max_samples=256, contamination='auto', random_state=seed, n_jobs=2)
    detector.fit(values)
    candidate_x = sparse.csr_matrix(processor.transform(candidates[CORE_FEATURES]), dtype=np.float32)
    scores = -detector.score_samples(candidate_x)
    return scores, exact_outlier_mask(scores)


def core_subgroup_tables(scored, candidates, outlier_mask, attacks):
    """Report predeclared income/SEX/RAC1P/outlier slices with frozen cutoffs."""
    return pd.concat([subgroup_metrics(scored, candidates, outlier_mask, **config).assign(method=method)
        for method, config in attacks['methods'].items()], ignore_index=True)


def reference_candidate_ranking(auxiliary_margins, target_reference_margins,
                                pool_ids, candidate_ids, *, seed=42):
    """Rank reference-output isolation without target outputs/membership labels.

    Fit a fixed Isolation Forest on each auxiliary record's vector of true-class
    probabilities across references. Candidate probabilities come exclusively
    from those same references. High isolation is a vulnerability PROXY, not
    GMIA's neighbor-selection rule or a demonstrated membership advantage.
    Auxiliary records have mixed IN/validation/OUT exposure to the references;
    target candidates are all OUT. This exposure mismatch can affect ranking.
    """
    pool_ids, candidate_ids = pd.Index(pool_ids), pd.Index(candidate_ids)
    auxiliary = np.asarray(auxiliary_margins, dtype=float)
    candidates = np.asarray(target_reference_margins, dtype=float)
    if (not pool_ids.is_unique or not candidate_ids.is_unique
            or not len(pool_ids) or not len(candidate_ids)
            or set(pool_ids) & set(candidate_ids)):
        raise ValueError('Require unique, nonempty, disjoint auxiliary and candidate IDs.')
    if (auxiliary.ndim != 2 or candidates.ndim != 2
            or auxiliary.shape[0] < 4 or candidates.shape[0] != auxiliary.shape[0]
            or auxiliary.shape[1] != len(pool_ids) or candidates.shape[1] != len(candidate_ids)
            or not np.isfinite(auxiliary).all() or not np.isfinite(candidates).all()):
        raise ValueError('Require aligned finite reference-by-record margin matrices.')
    detector = IsolationForest(n_estimators=100, max_samples=min(256, len(pool_ids)),
        contamination='auto', random_state=seed, n_jobs=2)
    detector.fit(expit(auxiliary.T).astype(np.float32))
    isolation = -detector.score_samples(expit(candidates.T).astype(np.float32))
    ranking = pd.DataFrame({'record_id': candidate_ids,
                            'reference_isolation_score': isolation})
    # Explicit ID tie-break avoids dependence on input ordering or memberships.
    ranking['_tie_id'] = ranking.record_id.astype(str)
    ranking = ranking.sort_values(['reference_isolation_score', '_tie_id'],
        ascending=[False, True], kind='stable').drop(columns='_tie_id').set_index('record_id')
    ranking['selection_rank'] = np.arange(1, len(ranking) + 1)
    return ranking


def _binomial_wilson(successes, trials):
    if not trials:
        return float('nan'), float('nan')
    z = 1.959963984540054
    fraction = successes / trials
    divisor = 1 + z*z/trials
    center = (fraction + z*z/(2*trials)) / divisor
    half = z * math.sqrt(fraction*(1-fraction)/trials + z*z/(4*trials*trials)) / divisor
    return center-half, center+half


def selected_record_metrics(scored, ranking, attacks, *, sizes=(100, 200)):
    """All methods on nested selected sets and all records; no new cutoffs.

    Membership labels are read only after the ranking has been fixed. Selected
    sets are not rebalanced. Precision/recall and counts use each existing
    auxiliary accuracy cutoff AND its separate low-FPR cutoff. AUC/ROC estimates
    are descriptive on the subset; they do not select or recalibrate thresholds.
    """
    if (not scored.index.is_unique or not ranking.index.is_unique
            or set(scored.index) != set(ranking.index)
            or not np.array_equal(ranking.selection_rank.to_numpy(), np.arange(1, len(ranking)+1))):
        raise ValueError('Require one fixed, complete candidate ranking aligned with target scores.')
    if (not sizes or len(set(sizes)) != len(sizes)
            or any(type(size) is not int or not 0 < size < len(ranking) for size in sizes)):
        raise ValueError('Selection sizes must be distinct positive integers below population size.')
    total_members = int(scored.membership.eq(1).sum())
    total_nonmembers = int(scored.membership.eq(0).sum())
    result = []
    for name, size in [('all_candidates', len(ranking))] + [(f'top_{size}', size) for size in sizes]:
        subset = scored.loc[ranking.index[:size]]
        for method, config in attacks['methods'].items():
            for cutoff_name, threshold in [('auxiliary_accuracy', config['threshold']),
                                           ('auxiliary_low_fpr', config['low_fpr_threshold'])]:
                metrics = score_metrics(subset.membership, subset[config['score_column']],
                    threshold=threshold)
                tp, fp, fn, tn = (metrics[key] for key in ['tp', 'fp', 'fn', 'tn'])
                claimed = tp+fp
                precision_ci = _binomial_wilson(tp, claimed)
                recall_ci = _binomial_wilson(tp, tp+fn)
                result.append(dict(selection=name, method=method, cutoff=cutoff_name,
                    selection_coverage=size/len(ranking),
                    member_selection_coverage=metrics['members']/total_members if total_members else np.nan,
                    nonmember_selection_coverage=metrics['nonmembers']/total_nonmembers if total_nonmembers else np.nan,
                    predicted_members=claimed, precision=tp/claimed if claimed else np.nan,
                    precision_ci95_low=precision_ci[0], precision_ci95_high=precision_ci[1],
                    recall=tp/(tp+fn) if tp+fn else np.nan,
                    recall_ci95_low=recall_ci[0], recall_ci95_high=recall_ci[1],
                    fpr=fp/(fp+tn) if fp+tn else np.nan,
                    precision_status='defined' if claimed else 'no_positive_predictions', **metrics))
    return pd.DataFrame(result)
