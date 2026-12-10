"""Classical baselines and controlled feature experiments for EventFlow.

All development uses the shared local split. This module never reads test data.
"""
from pathlib import Path
import argparse
import json
import time
import warnings
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from threadpoolctl import threadpool_limits

SEED = 2210
MAX_SAMPLES = 160000


def make_training(bundle, cols, all_train=False, max_samples=MAX_SAMPLES, seed=SEED):
    """Sample target rows uniformly, never mixing a system across local splits.

    Returns X, y, and a (sequence index, current event position) provenance array.
    The sampling is identical for every feature set and family for a given split.
    """
    indices = np.arange(len(bundle['X'])) if all_train else np.asarray(bundle['train_idx'])
    lengths = np.asarray([len(bundle['events'][i])-1 for i in indices], dtype=np.int64)
    boundaries = np.cumsum(lengths)
    n_total = int(boundaries[-1])
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(n_total, size=min(max_samples, n_total), replace=False))
    owner = np.searchsorted(boundaries, selected, side='right')
    starts = np.r_[0, boundaries[:-1]]
    positions = selected-starts[owner]
    seq = indices[owner]
    cols = np.asarray(cols, dtype=np.int64)
    x = np.empty((len(selected), len(cols)), dtype=np.float32)
    y = np.empty(len(selected), dtype=np.int64)
    for k, i in enumerate(indices):
        lo, hi = np.searchsorted(owner, [k, k+1])
        if lo == hi:
            continue
        pos = positions[lo:hi]
        x[lo:hi] = bundle['X'][i][pos][:, cols]
        y[lo:hi] = bundle['events'][i][pos+1]
    return x, y, np.column_stack([seq, positions])


def make_validation(bundle, cols):
    indices = np.asarray(bundle['val_idx'])
    ends = [bundle['cutoffs'][str(int(i))] for i in indices]
    x = np.asarray([bundle['X'][i][c-1, cols] for i, c in zip(indices, ends)], dtype=np.float32)
    y = np.asarray([bundle['events'][i][c] for i, c in zip(indices, ends)], dtype=np.int64)
    ids = np.asarray([bundle['ids'][i] for i in indices])
    prev = np.asarray([bundle['events'][i][c-1] for i, c in zip(indices, ends)], dtype=np.int64)
    return x, y, ids, prev


def aligned_probabilities(model, x, n_classes):
    p = np.zeros((len(x), n_classes), dtype=np.float64)
    p[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x)
    if not np.all(np.isfinite(p)) or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError('Invalid probability matrix')
    return p


def make_estimator(family, config):
    if family == 'logistic':
        return LogisticRegression(**config)
    if family == 'hgb':
        return HistGradientBoostingClassifier(**config)
    raise ValueError(f'Unsupported family: {family}')


def refit(bundle, family, config, cols, output_path, max_samples=MAX_SAMPLES):
    """Refit a locked configuration on all training systems, with no test access."""
    x, y, rows = make_training(bundle, cols, all_train=True, max_samples=max_samples)
    model = make_estimator(family, config)
    start = time.perf_counter()
    with threadpool_limits(limits=3), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x, y)
    payload = {'model': model, 'family': family, 'config': config,
               'columns': list(cols), 'classes': bundle['classes'], 'seed': SEED,
               'sample_count': len(y), 'fit_seconds': time.perf_counter()-start,
               'warnings': [str(w.message) for w in caught]}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_path, compress=3)
    return payload


def run_experiments(bundle_path='data/prepared.joblib'):
    bundle = joblib.load(bundle_path)
    out = Path('results/classical'); out.mkdir(parents=True, exist_ok=True)
    models = Path('models/classical'); models.mkdir(parents=True, exist_ok=True)
    all_cols = list(range(len(bundle['feature_names'])))
    x_all, y_train, rows = make_training(bundle, all_cols)
    x_val, y_val, ids, prev = make_validation(bundle, all_cols)
    n_classes = len(bundle['classes'])
    assert set(y_train) == set(range(n_classes))
    assert not set(np.asarray(bundle['train_idx'])).intersection(set(np.asarray(bundle['val_idx'])))
    np.savez_compressed(out/'training_sample.npz', rows=rows)
    provenance = {'seed': SEED, 'sample_count': len(rows), 'max_samples': MAX_SAMPLES,
                  'available_train_targets': int(sum(len(bundle['events'][i])-1 for i in bundle['train_idx'])),
                  'sample_sha256': hashlib.sha256(rows.tobytes()).hexdigest(),
                  'sampling': 'Uniform target rows without replacement, sorted by system and current position'}
    (out/'sampling.json').write_text(json.dumps(provenance, indent=2))
    records = []

    def save_record(record, probabilities):
        record['validation_count'] = len(y_val)
        record['val_log_loss'] = float(log_loss(y_val, probabilities, labels=np.arange(n_classes)))
        record['val_accuracy'] = float(accuracy_score(y_val, probabilities.argmax(1)))
        record['sample_count'] = len(y_train)
        record['seed'] = SEED
        record['probability_file'] = str(out/f"{record['trial_id']}_validation.npz")
        np.savez_compressed(record['probability_file'], probabilities=probabilities,
                            y=y_val, ids=ids, classes=np.asarray(bundle['classes']))
        records.append(record)
        (out/'experiments.json').write_text(json.dumps(records, indent=2))
        pd.DataFrame([{**r, 'config': json.dumps(r['config']), 'columns': json.dumps(r['columns']),
                       'warnings': json.dumps(r.get('warnings', []))} for r in records]).to_csv(out/'experiments.csv', index=False)
        print(f"{record['trial_id']}: loss={record['val_log_loss']:.6f}, accuracy={record['val_accuracy']:.4f}, fit={record['fit_seconds']:.1f}s", flush=True)
        return record

    uniform = np.full((len(y_val), n_classes), 1/n_classes)
    save_record({'trial_id':'uniform','family':'uniform','feature_set':'none','config':{},'columns':[],
                 'fit_seconds':0.,'model_file':None,'warnings':[]},uniform)
    counts = np.ones((n_classes,n_classes),dtype=np.float64)
    current = np.asarray([bundle['events'][i][pos] for i,pos in rows])
    np.add.at(counts,(current,y_train),1)
    transition = counts/counts.sum(1,keepdims=True)
    transition_path = models/'transition.joblib'
    joblib.dump({'probabilities':transition,'classes':bundle['classes'],'alpha':1.,'sample_count':len(y_train)},transition_path)
    save_record({'trial_id':'transition','family':'transition','feature_set':'last_event','config':{'alpha':1.},
                 'columns':bundle['groups']['event'],'fit_seconds':0.,'model_file':str(transition_path),'warnings':[]},transition[prev])

    def trial(trial_id, family, config, cols, feature_set):
        model = make_estimator(family,config)
        start = time.perf_counter()
        with threadpool_limits(limits=3), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(x_all[:,cols], y_train)
            probabilities = aligned_probabilities(model,x_val[:,cols],n_classes)
        elapsed = time.perf_counter()-start
        model_path=models/f'{trial_id}.joblib'
        joblib.dump({'model':model,'family':family,'config':config,'columns':cols,'classes':bundle['classes'],
                     'seed':SEED,'sample_count':len(y_train)},model_path,compress=3)
        n_iter = np.asarray(getattr(model,'n_iter_',config.get('max_iter',0))).tolist()
        return save_record({'trial_id':trial_id,'family':family,'feature_set':feature_set,'config':config,
                            'columns':cols,'fit_seconds':elapsed,'n_iter':n_iter,'model_file':str(model_path),
                            'warnings':[str(w.message) for w in caught]}, probabilities)

    current_cols = sorted(bundle['groups']['event']+bundle['groups']['context']+bundle['groups']['sensor'])
    for c in [.1,1.]:
        trial('logistic_c'+str(c).replace('.','p'),'logistic',
              {'C':c,'solver':'lbfgs','max_iter':200,'random_state':SEED},current_cols,'current_row')
    hgb_configs = [
        {'max_iter':80,'max_leaf_nodes':15},
        {'max_iter':140,'max_leaf_nodes':31},
    ]
    hgb_records = []
    for choice in hgb_configs:
        config = {'learning_rate':.1,'l2_regularization':5.,'max_bins':63,
                  'early_stopping':False,'random_state':SEED,**choice}
        hgb_records.append(trial(f"hgb_{choice['max_iter']}_{choice['max_leaf_nodes']}",'hgb',config,all_cols,'all'))
    best = min(hgb_records,key=lambda r:r['val_log_loss'])
    config = best['config']
    no_history = [i for i in all_cols if i not in bundle['groups']['history']]
    sensor_history = [i for i,n in enumerate(bundle['feature_names']) if n.startswith('delta_') or n.startswith('mean8_')]
    sensor_set = set(bundle['groups']['sensor']+sensor_history)
    no_sensor = [i for i in all_cols if i not in sensor_set]
    no_time = [i for i in all_cols if i not in bundle['groups']['time']]
    trial('hgb_no_history','hgb',config,no_history,'no_history')
    trial('hgb_no_sensor','hgb',config,no_sensor,'no_sensor_or_sensor_history')
    trial('hgb_no_time','hgb',config,no_time,'no_time')
    candidates = [r for r in records if r['family'] in ['logistic','hgb']]
    selected = min(candidates,key=lambda r:r['val_log_loss'])
    (out/'best_classical.json').write_text(json.dumps(selected,indent=2))
    print('Classical development complete. Best: '+selected['trial_id'],flush=True)
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',default='data/prepared.joblib')
    args=parser.parse_args()
    run_experiments(args.bundle)
