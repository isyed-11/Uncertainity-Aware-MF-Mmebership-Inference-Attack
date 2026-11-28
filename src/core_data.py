"""Nine shared ACSIncome predictors for the reduced-schema Exp 3 study."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .data import TARGET
from .expanded_data import build_expanded_preprocessor


# RELP is absent in 2023; do not equate it with the newer RELSHIPP codes.
CORE_FEATURES = ['AGEP', 'COW', 'SCHL', 'MAR', 'OCCP', 'POBP', 'WKHP', 'SEX', 'RAC1P']
CORE_NUMERIC = ['AGEP', 'WKHP']


def load_core_year(year):
    """Keep the expanded study's eligibility, nominal labels and raw-row IDs.

    Only nine predictors are read. No additional complete-case filtering or
    relationship-code mapping is performed. Income and survey weight are used
    only for eligibility/labels and are never returned as predictors.
    """
    if year not in (2014, 2023):
        raise ValueError('This study supports the 2014 auxiliary and 2023 target years.')
    filename = 'ss14pca.csv' if year == 2014 else 'psam_p06.csv'
    path = Path(f'data/raw/folktables/{year}/1-Year') / filename
    raw = pd.read_csv(path, usecols=CORE_FEATURES + ['PINCP', 'PWGTP'],
                      low_memory=False, skipinitialspace=True)
    for column in raw:
        raw[column] = pd.to_numeric(raw[column], errors='raise')
    keep = (raw.AGEP > 16) & (raw.PINCP > 100) & (raw.WKHP > 0) & (raw.PWGTP >= 1)
    frame = raw.loc[keep, CORE_FEATURES].astype('float32').copy()
    frame[TARGET] = (raw.loc[keep, 'PINCP'] > 50_000).astype('int64')
    frame.index = pd.Index([f'acs_{year}_{i}' for i in frame.index], name='record_id')
    if frame.empty or frame[TARGET].nunique() != 2:
        raise ValueError('Expected nonempty ACS data with both income classes.')
    if np.isinf(frame[CORE_FEATURES].to_numpy()).any():
        raise ValueError('Infinite predictor value.')
    return frame


def build_core_preprocessor():
    """Use the existing sparse preprocessing recipe on the nine fields only."""
    preprocessor = build_expanded_preprocessor()
    preprocessor.set_params(transformers=[
        (name, transformer, [column for column in columns if column in CORE_FEATURES])
        for name, transformer, columns in preprocessor.transformers
    ])
    return preprocessor


def preprocess_core_partitions(partitions):
    """Fit imputation, scaling and encoding strictly on target training rows."""
    preprocessor = build_core_preprocessor().fit(partitions['train'][CORE_FEATURES])
    arrays = {name: {
        'X': sparse.csr_matrix(preprocessor.transform(part[CORE_FEATURES]), dtype=np.float32),
        'y': part[TARGET].to_numpy(dtype=np.int64, copy=True),
        'record_ids': part.index.to_numpy(copy=True),
    } for name, part in partitions.items()}
    for name, values in arrays.items():
        if not np.isfinite(values['X'].data).all():
            raise ValueError(f'Invalid transformed values in {name}.')
    return preprocessor, arrays


def core_feature_inventory(training):
    """Describe only the nine training predictors, before one-hot encoding."""
    return pd.DataFrame([{
        'feature': column, 'group': 'shared_ACSIncome',
        'type': 'numeric' if column in CORE_NUMERIC else 'categorical',
        'unique_nonmissing': int(training[column].nunique(dropna=True)),
        'missing_fraction': float(training[column].isna().mean()),
    } for column in CORE_FEATURES]).set_index('feature')
