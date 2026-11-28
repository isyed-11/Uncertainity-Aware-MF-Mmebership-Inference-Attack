"""Fixed-placeholder queries and auxiliary-only calibration; no work on import."""

import numpy as np
from sklearn.metrics import roc_curve

from .expanded_data import EXPANDED_FEATURES
from .membership_attack import PAPER_FEATURES, threshold_for_fpr


# Predeclared native codes, not estimated from any candidate or donor table.
# MAR=1: married; WKHP=40: hours/week; COW=1: private for-profit; SEX=1: male.
FIXED_PLACEHOLDERS = {'MAR': 1.0, 'WKHP': 40.0, 'COW': 1.0, 'SEX': 1.0}


def fixed_placeholder_mask(frame, hidden, *, feature_columns=None):
    """Discard hidden columns before inserting constants; accept predictors only.

    Visible values, row order and index are preserved. The hidden original
    values are not used, including when they are NaN or invalid. Labels and
    record-ID columns must not be passed to this feature-only interface. The
    default requires the original 48 fields; the core study opts into nine.
    """
    hidden = list(hidden)
    if not hidden or len(set(hidden)) != len(hidden):
        raise ValueError('Specify distinct hidden fields.')
    if set(hidden) - set(FIXED_PLACEHOLDERS):
        raise ValueError('Only MAR, WKHP, COW and SEX have predeclared placeholders.')
    from .core_data import CORE_FEATURES
    expected = list(EXPANDED_FEATURES if feature_columns is None else feature_columns)
    if expected not in (EXPANDED_FEATURES, CORE_FEATURES):
        raise ValueError('Use the declared expanded or core predictor schema.')
    if len(frame.columns) != len(expected) or set(frame) != set(expected):
        raise ValueError(f'Pass exactly the {len(expected)} native predictor columns, without labels.')
    masked = frame.drop(columns=hidden).copy()
    for column in hidden:
        masked[column] = FIXED_PLACEHOLDERS[column]
    return masked.loc[:, frame.columns]


def calibrate_frozen_attack(classifier, validation):
    """Select two cutoffs on auxiliary validation; never fit the classifier.

    Maximize validation balanced accuracy (Youden's J) and separately select
    a conservative cutoff with empirical validation FPR <= 1%. Target and
    auxiliary-test data are not arguments to this function.
    """
    if set(validation['membership'].unique()) != {0, 1}:
        raise ValueError('Calibration requires both membership classes.')
    features = list(classifier.feature_names_in_)
    if features != PAPER_FEATURES:
        raise ValueError('Expected the existing four-feature paper attack.')
    scores = classifier.predict_proba(validation[features])[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite calibration scores.')
    labels = validation['membership'].to_numpy(dtype=int)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return {
        'accuracy_threshold': float(thresholds[np.argmax(tpr - fpr)]),
        'low_fpr_threshold': threshold_for_fpr(labels, scores),
    }
