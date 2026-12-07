"""Strict, shared participant-disjoint split loading for PD speech trainers."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

PROTOCOL = 'participant_disjoint_v1'
SPLITS = ('model_train', 'val', 'test')
EXCLUDED_SPLIT = 'excluded_dev'

def _key(path):
    return os.path.normcase(os.path.normpath(os.path.abspath(os.path.expanduser(str(path)))))

def validate_split_manifest(manifest_path, clients):
    path = Path(manifest_path).expanduser().resolve(strict=True)
    df = pd.read_csv(path, dtype={'client': str, 'split': str, 'path': str, 'participant_id': str})
    required = {'client', 'split', 'path', 'participant_id', 'label'}
    if not required <= set(df.columns):
        raise ValueError(f'Missing manifest columns: {sorted(required-set(df.columns))}')
    if df.empty or df[list(required)].isna().any().any():
        raise ValueError('Empty manifest or missing required values')
    df['client'] = df['client'].str.upper().str.strip()
    df['split'] = df['split'].str.strip()
    df['participant_id'] = df['participant_id'].str.strip()
    df['label'] = pd.to_numeric(df['label'], errors='raise').astype(int)
    df['path_key'] = df['path'].map(_key)
    if set(df.client) != {c.upper() for c in clients} or not set(SPLITS).issubset(set(df.split)) or not set(df.split).issubset(set(SPLITS) | {EXCLUDED_SPLIT}):
        raise ValueError('Manifest cohort/split coverage does not match request')
    if not df.label.isin([0, 1]).all() or df.participant_id.eq('').any() or df.participant_id.str.upper().str.startswith('UNPARSED_').any():
        raise ValueError('Invalid label or unresolved participant ID')
    if df.duplicated(['client','path_key']).any():
        raise ValueError('Duplicate recording paths in manifest')
    if df.groupby(['client','participant_id']).label.nunique().gt(1).any():
        raise ValueError('Conflicting participant labels')
    for cid in clients:
        g = df[df.client == cid.upper()]
        test_ids = set(g.loc[g.split == 'test', 'participant_id'])
        excluded = g[g.split == EXCLUDED_SPLIT]
        if not set(excluded.participant_id).issubset(test_ids):
            raise ValueError(f'{cid}: excluded development IDs must be in test')
        active = g[g.split.isin(SPLITS)]
        if active.groupby('participant_id').split.nunique().gt(1).any():
            raise ValueError(f'{cid}: participant overlap between active splits')
        if set(active.loc[active.split != 'test', 'participant_id']) & test_ids:
            raise ValueError(f'{cid}: development/test participant overlap')
    for cid in clients:
        g = df[df.client == cid.upper()]
        for split in SPLITS:
            s = g[g.split == split]
            if s.empty or s.label.nunique() != 2:
                raise ValueError(f'{cid}/{split}: missing records or PD/HC class')
    return df, hashlib.sha256(path.read_bytes()).hexdigest()

def resolve_client_split(manifest_df, cid, train_paths, train_labels, test_paths, test_labels):
    cid = cid.upper()
    g = manifest_df[manifest_df.client == cid]
    original = {}
    for source, paths, labels in [('development', train_paths, train_labels), ('test', test_paths, test_labels)]:
        for p, y in zip(paths, labels):
            key = _key(p)
            if key in original:
                raise ValueError(f'{cid}: duplicate scanned recording: {p}')
            original[key] = (p, int(y), source)
    manifest_keys = set(g.path_key)
    if set(original) != manifest_keys:
        missing = sorted(set(original)-manifest_keys)
        extra = sorted(manifest_keys-set(original))
        raise ValueError(f'{cid}: scanner/manifest mismatch; unlisted={missing[:3]}, extra={extra[:3]}')
    result = {}
    for split in SPLITS:
        rows = g[g.split == split]
        paths, labels = [], []
        for r in rows.itertuples():
            p, y, source = original[r.path_key]
            expected = 'test' if split == 'test' else 'development'
            if source != expected or y != int(r.label):
                raise ValueError(f'{cid}: source or label mismatch for {p}')
            paths.append(p); labels.append(y)
        result[split] = (paths, np.asarray(labels, dtype=np.int64))
    for r in g[g.split == EXCLUDED_SPLIT].itertuples():
        p, y, source = original[r.path_key]
        if source != 'development' or y != int(r.label):
            raise ValueError(f'{cid}: excluded recording source/label mismatch: {p}')
    return result

def write_split_provenance(outdir, manifest_path, split_sha256, clients, seed):
    os.makedirs(outdir, exist_ok=True)
    record = {'protocol': PROTOCOL, 'split_sha256': split_sha256,
              'manifest': str(Path(manifest_path).expanduser().resolve()),
              'clients': [str(c).upper() for c in clients], 'seed': int(seed)}
    path = Path(outdir) / 'participant_split_provenance.json'
    path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return path
