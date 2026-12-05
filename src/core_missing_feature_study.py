"""Same-year, complete vs placeholder vs conditional-reconstruction MIA.

All work is opt-in. Models stay in memory; no training or queries on import.
Per-candidate OUT references are recomputed from the SAME partial/completed
query seen by the attacked model, never from the hidden true feature values.
"""
import gc

import numpy as np
import pandas as pd

from .core_data import CORE_FEATURES
from .core_same_year_mia import (
    query_core_outputs, verify_core_recipe, reference_candidate_ranking,
    _binomial_wilson,
)
from .core_mia_repeatability import (
    ONE_SIDED, ONE_SIDED_COLUMN, one_sided_out_score, auxiliary_validation_scores,
)
from .data import TARGET
from .mask_only_mia import fixed_placeholder_mask
from .notebook_output import quiet_output
from .paper_attack_features import make_probability_oracle, extract_paper_features
from .same_year_mia import gaussian_out_score, score_metrics, validation_thresholds
from .shadow_models import train_shadow_model
from .uncertainty_mf_mia import aggregation_predictions, fit_aggregation


MISSING_MASKS = {
    'MAR': ['MAR'], 'WKHP': ['WKHP'],
    'MAR+COW': ['MAR', 'COW'], 'COW+SEX': ['COW', 'SEX'],
    'MAR+WKHP+SEX': ['MAR', 'WKHP', 'SEX'],
    'WKHP+COW+SEX': ['WKHP', 'COW', 'SEX'],
    'MAR+WKHP+COW+SEX': ['MAR', 'WKHP', 'COW', 'SEX'],
}


def method_configs(attacks):
    configs = {name:dict(value) for name,value in attacks['methods'].items()}
    one = auxiliary_validation_scores(attacks)[ONE_SIDED]
    threshold, low = validation_thresholds(one, ONE_SIDED_COLUMN)
    configs[ONE_SIDED] = dict(score_column=ONE_SIDED_COLUMN,
        threshold=threshold, low_fpr_threshold=low)
    return configs


def rebuild_query_references(bank, train_config, *, seed=42, progress=None):
    """Rebuild released references and verify their original split/IN/OUT recipe.

    Existing bank margins must agree on the FULL auxiliary pool before the new
    copies can supply partial queries. Base attacks are not refitted here.
    Store model/preprocessor pairs only, not their full training attack tables.
    """
    pool, references = bank['pool'], []
    for index, original_margins in enumerate(bank['auxiliary_margins']):
        model_seed = seed+10*index
        if progress:
            progress(f'Rebuilding query reference {index+1}/{len(bank["auxiliary_margins"])}')
        config = dict(train_config, seed=model_seed)
        with quiet_output():
            shadow = train_shadow_model(pool, 'mlp', seed=model_seed,
                parameters=config, schema='core_acs')
            verify_core_recipe(shadow['preprocessor'], shadow['metadata'], config)
            out = pool.index.isin(shadow['partition_ids']['nonmembers'])
            if not np.array_equal(out, bank['pure_out_masks'][index]):
                raise ValueError('Rebuilt reference has different OUT IDs; rebuild the base study.')
            oracle = make_probability_oracle(shadow['model'], shadow['preprocessor'], schema='acs')
            observed = query_core_outputs(oracle, pool).class_scaled_logit.to_numpy()
        if not np.allclose(observed, original_margins, rtol=1e-5, atol=1e-5):
            raise ValueError('Rebuilt reference differs from the frozen base study; rerun the preceding setup.')
        references.append(dict(model=shadow['model'], preprocessor=shadow['preprocessor']))
        del shadow, oracle
        gc.collect()
    return references


def role_rows(bank, roles):
    """Use grouped held-out meta/calibration/test IDs, excluding base-fit IDs."""
    names = ['meta', 'calibration', 'test']
    for i, name in enumerate(names):
        if not set(roles[name]) <= set(bank['pool'].index):
            raise ValueError('Unknown auxiliary role IDs.')
        for other in names[i+1:]+['base', 'reconstruction']:
            if set(roles[name]) & set(roles[other]):
                raise ValueError('Auxiliary record roles must be disjoint.')
    lookup = {record_id:role for role in names for record_id in roles[role]}
    rows = bank['shadow_rows'].loc[bank['shadow_rows'].record_id.isin(lookup),
        ['record_id','reference_index','membership']].copy()
    rows['role'] = rows.record_id.map(lookup)
    if rows.duplicated(['record_id','reference_index']).any():
        raise ValueError('Duplicate auxiliary pseudo-target rows.')
    return rows


def _base_scores(outputs, centers, attacks, configs):
    result = pd.DataFrame(index=outputs.index)
    for method, key in [('paper_rf','paper'), ('rich_rf','rich')]:
        classifier = attacks[key]['classifier']
        result[configs[method]['score_column']] = classifier.predict_proba(
            outputs[list(classifier.feature_names_in_)])[:,1]
    result[configs['negative_loss']['score_column']] = -outputs.cross_entropy.to_numpy()
    result[configs['difficulty_margin']['score_column']] = outputs.class_scaled_logit.to_numpy()-centers
    result[configs['offline_lira']['score_column']] = gaussian_out_score(
        outputs.class_scaled_logit.to_numpy(), centers, attacks['offline']['scale'])
    result[ONE_SIDED_COLUMN] = one_sided_out_score(
        outputs.class_scaled_logit.to_numpy(), centers, attacks['offline']['scale'])
    return result


def complete_auxiliary_scores(bank, attacks, roles, configs):
    """Reuse full-feature scores from the base study, on the same usable cohort."""
    annotations = role_rows(bank, roles)
    original = bank['shadow_rows'].merge(annotations[['record_id','reference_index','role']],
        on=['record_id','reference_index'], how='inner', validate='one_to_one')
    offline = pd.concat(attacks['offline_splits'].values(), ignore_index=True)
    original = original.merge(offline[['record_id','reference_index','out_center','out_reference_count']],
        on=['record_id','reference_index'], how='inner', validate='one_to_one')
    outputs = _base_scores(original, original.out_center.to_numpy(), attacks, configs)
    return pd.concat([original[['record_id','reference_index','membership','role']].reset_index(drop=True),
                      outputs.reset_index(drop=True)], axis=1)


def _predictors_only(frame):
    if not frame.index.is_unique or list(frame.columns) != CORE_FEATURES:
        raise ValueError('Pass unique IDs and exactly the nine predictor fields, without annotations.')


def _with_labels(frame, labels):
    result = frame.copy()
    if not labels.index.equals(frame.index):
        raise ValueError('Known income labels must align exactly with completed inputs.')
    result[TARGET] = labels.to_numpy()
    return result


def _walked_outputs(query, inputs, labels, outputs, walk_config):
    walked, audit = extract_paper_features(query, inputs, labels.to_numpy(),
        config=walk_config, include_blind_walk=True, numeric_protocol=None)
    outputs = outputs.copy()
    outputs['blind_walk'] = walked.blind_walk.to_numpy()
    return outputs, audit


def score_partial_draw(references, target_query, auxiliary_inputs, target_inputs,
                       auxiliary_labels, target_labels, bank, rows, attacks, configs, *,
                       walk_config=None, minimum_out=3, progress=None):
    """One common set of filled queries supplies all six base scores.

    Both frames contain already masked or reconstructed predictors only.
    Target membership labels are neither an argument nor attached here. All
    reference responses and candidate OUT centers use those same filled rows.
    """
    _predictors_only(auxiliary_inputs)
    _predictors_only(target_inputs)
    if (set(auxiliary_inputs.index) & set(target_inputs.index)
            or len(references) != len(bank['auxiliary_margins'])
            or not set(rows.record_id) <= set(auxiliary_inputs.index)
            or not set(auxiliary_inputs.index) <= set(bank['pool'].index)
            or set(target_inputs.index) != set(bank['candidates'].index)):
        raise ValueError('Partial-query IDs/references do not match the frozen base study.')
    aux_labelled = _with_labels(auxiliary_inputs, auxiliary_labels)
    target_labelled = _with_labels(target_inputs, target_labels)
    auxiliary_margins, target_margins, own_outputs, oracles = [], [], {}, []
    for index, reference in enumerate(references):
        if progress:
            progress(f'Partial-query reference probabilities {index+1}/{len(references)}')
        oracle = make_probability_oracle(reference['model'], reference['preprocessor'], schema='acs')
        oracles.append(oracle)
        with quiet_output():
            outputs = query_core_outputs(oracle, aux_labelled)
            target_outputs = query_core_outputs(oracle, target_labelled)
        auxiliary_margins.append(outputs.class_scaled_logit.to_numpy())
        target_margins.append(target_outputs.class_scaled_logit.to_numpy())
        ids = rows.loc[rows.reference_index.eq(index),'record_id']
        own_outputs[index] = outputs.loc[ids].copy()
    auxiliary_margins, target_margins = np.asarray(auxiliary_margins), np.asarray(target_margins)
    aux_pieces, audits, skipped = [], {}, 0
    for index, group in rows.groupby('reference_index', sort=True):
        index = int(index)
        pool_positions = bank['pool'].index.get_indexer(group.record_id)
        query_positions = auxiliary_inputs.index.get_indexer(group.record_id)
        eligible = bank['pure_out_masks'][:,pool_positions].copy()
        eligible[index] = False
        usable = eligible.sum(axis=0) >= minimum_out
        skipped += int((~usable).sum())
        group = group.loc[usable].copy()
        if group.empty:
            continue
        values = auxiliary_margins[:,query_positions[usable]]
        centers = np.nanmedian(np.where(eligible[:,usable], values, np.nan),axis=0)
        inputs = auxiliary_inputs.loc[group.record_id]
        with quiet_output():
            outputs, audit = _walked_outputs(oracles[index], inputs,
                auxiliary_labels.loc[inputs.index], own_outputs[index].loc[inputs.index], walk_config)
        scores = _base_scores(outputs, centers, attacks, configs)
        aux_pieces.append(pd.concat([group.reset_index(drop=True), scores.reset_index(drop=True)],axis=1))
        audits[f'auxiliary_reference_{index}'] = audit
    if not aux_pieces:
        raise ValueError('No partial-query auxiliary records have sufficient strict OUT references.')
    with quiet_output():
        target_outputs = query_core_outputs(target_query, target_labelled)
        target_outputs, audits['target'] = _walked_outputs(target_query, target_inputs,
            target_labels, target_outputs, walk_config)
    target_scores = _base_scores(target_outputs, np.median(target_margins,axis=0), attacks, configs)
    return dict(auxiliary=pd.concat(aux_pieces,ignore_index=True), target=target_scores,
        auxiliary_margins=auxiliary_margins, target_margins=target_margins,
        skipped_auxiliary_observations=skipped, audits=audits)


def mask_only_queries(bank, hidden):
    """Drop true hidden values before any query or reconstruction processing."""
    return (fixed_placeholder_mask(bank['pool'][CORE_FEATURES],hidden,feature_columns=CORE_FEATURES),
            fixed_placeholder_mask(bank['candidates'][CORE_FEATURES],hidden,feature_columns=CORE_FEATURES))


def visible_ranking(masked_scores, bank, *, seed=42):
    """Same ranking rule, using mask-only reference responses exclusively."""
    return reference_candidate_ranking(masked_scores['auxiliary_margins'],
        masked_scores['target_margins'],bank['pool'].index,bank['candidates'].index,seed=seed)


def _evaluation_rows(labels, values, *, threshold, low_threshold, annotations):
    rows=[]
    for cutoff, value in [('accuracy',threshold),('low_fpr',low_threshold)]:
        metrics=score_metrics(labels,values,threshold=value)
        tp,fp,fn,tn=(metrics[key] for key in ['tp','fp','fn','tn'])
        claims=tp+fp
        lower,upper=_binomial_wilson(tp,claims)
        rows.append(dict(annotations,cutoff=cutoff,**metrics,
            precision=tp/claims if claims else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan,
            fpr=fp/(fp+tn) if fp+tn else np.nan,predicted_members=claims,
            precision_ci95_low=lower,precision_ci95_high=upper))
    return rows


def evaluate_variant(auxiliary, target, ranking, column, thresholds, *,
                     access, aggregation, threshold_source, base_attack, mask, sizes=(100,200)):
    """Evaluate only; cutoffs are fitted separately without target labels."""
    if (not target.index.is_unique or not ranking.index.is_unique
            or set(target.index) != set(ranking.index)
            or not np.array_equal(ranking.selection_rank,np.arange(1,len(ranking)+1))):
        raise ValueError('Require a fixed, complete candidate ranking aligned with target scores.')
    rows=[]
    test=auxiliary.loc[auxiliary.role.eq('test')]
    common=dict(mask=mask,base_attack=base_attack,access=access,aggregation=aggregation,
        threshold_source=threshold_source)
    rows.extend(_evaluation_rows(test.membership,test[column],threshold=thresholds['accuracy'],
        low_threshold=thresholds['low_fpr'],annotations=dict(common,dataset='auxiliary_test',selection='all_candidates')))
    for name,count in [('all_candidates',len(ranking))]+[(f'top_{n}',n) for n in sizes]:
        if count > len(ranking):
            raise ValueError('Selected subset exceeds candidate population.')
        part=target.loc[ranking.index[:count]]
        rows.extend(_evaluation_rows(part.membership,part[column],threshold=thresholds['accuracy'],
            low_threshold=thresholds['low_fpr'],annotations=dict(common,dataset='target',selection=name)))
    return rows


def calibrate_single(auxiliary, column):
    validation=auxiliary.loc[auxiliary.role.eq('calibration')]
    accuracy,low=validation_thresholds(validation,column)
    return dict(accuracy=accuracy,low_fpr=low)


def summarize_draw_tables(auxiliary_draws, target_draws, column):
    """Align identical pseudo-target cohorts; single/mean/std share the draws."""
    if len(auxiliary_draws) != len(target_draws) or len(auxiliary_draws)<2:
        raise ValueError('Require aligned auxiliary/target completion draws, K >= 2.')
    first=auxiliary_draws[0]
    keys=['record_id','reference_index','membership','role']
    for frame in auxiliary_draws[1:]:
        pd.testing.assert_frame_equal(first[keys].reset_index(drop=True),frame[keys].reset_index(drop=True))
    for frame in target_draws[1:]:
        if not frame.index.equals(target_draws[0].index):
            raise ValueError('Completion draws changed target ID ordering.')
    def summaries(values,index=None):
        matrix=np.column_stack(values)
        if not np.isfinite(matrix).all(): raise ValueError('Nonfinite completion scores.')
        return pd.DataFrame(dict(single=matrix[:,0],mean=matrix.mean(axis=1),
            std=matrix.std(axis=1,ddof=0)),index=index)
    auxiliary=pd.concat([first[keys].reset_index(drop=True),
        summaries([frame[column].to_numpy() for frame in auxiliary_draws])],axis=1)
    target=summaries([frame[column].to_numpy() for frame in target_draws],target_draws[0].index)
    return auxiliary,target


def reconstruction_variants(auxiliary, target, *, seed=42):
    """Meta-only fitting; calibration-only cutoffs; matched mean/std RF controls."""
    meta=auxiliary.loc[auxiliary.role.eq('meta')]
    calibration=auxiliary.loc[auxiliary.role.eq('calibration')]
    with quiet_output():
        learned,thresholds=fit_aggregation(meta,calibration,seed=seed)
    aux_predictions=aggregation_predictions(auxiliary,learned)
    target_predictions=aggregation_predictions(target,learned)
    variants=[]
    for name in ['single','average','learned_mean','uncertainty']:
        aux=auxiliary[['record_id','reference_index','membership','role']].copy()
        aux['score']=aux_predictions[name]
        frame=pd.DataFrame(dict(score=target_predictions[name]),index=target.index)
        variants.append((name,aux,frame,thresholds[name]))
    return variants
