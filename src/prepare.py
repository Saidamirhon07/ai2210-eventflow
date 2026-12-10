"""Causal feature construction and one shared, system-disjoint validation split."""
from pathlib import Path
import argparse, hashlib, json, platform
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 2210
CATS = ['subsystem', 'shift_code', 'operator_group', 'device_family', 'firmware_channel']
EXCLUDE = {'sequence_id', 'event_index', 'timestamp', 'event_type', *CATS}

def rolling_mean(a, window):
    """Trailing, inclusive, NaN-aware mean; no future values."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1: a = a[:, None]
    good = np.isfinite(a)
    cs = np.vstack([np.zeros(a.shape[1]), np.cumsum(np.where(good, a, 0), axis=0)])
    ct = np.vstack([np.zeros(a.shape[1]), np.cumsum(good, axis=0)])
    hi = np.arange(1, len(a)+1); lo = np.maximum(0, hi-window)
    den = ct[hi]-ct[lo]
    return np.divide(cs[hi]-cs[lo], den, out=np.full_like(cs[hi], np.nan), where=den>0)

def schema_from_train(df):
    return {'classes': sorted(df.event_type.unique().tolist()),
            'categories': {c: sorted(df[c].astype(str).unique().tolist()) for c in CATS},
            'numeric': [c for c in df if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]}

def raw_features(frame, schema):
    """Return independent history arrays plus an explicit feature-to-group map."""
    xs, es, ids, names, groups = [], [], [], [], {}
    classes = schema['classes']; lookup = {s:i for i,s in enumerate(classes)}
    for sid, s in frame.groupby('sequence_id', sort=True):
        s = s.sort_values('event_index', kind='stable')
        if s.event_index.duplicated().any(): raise ValueError(f'Duplicate event index: {sid}')
        if np.any(np.diff(s.timestamp.to_numpy()) < 0): raise ValueError(f'Time goes backwards: {sid}')
        ev = s.event_type.map(lookup)
        if ev.isna().any(): raise ValueError('Unknown event class')
        ev = ev.to_numpy(dtype=np.int64)
        one = np.eye(len(classes), dtype=np.float32)[ev]
        parts, ns, gs = [], [], {}
        def add(group, arr, labels):
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 1: arr = arr[:, None]
            gs.setdefault(group, []).extend(range(len(ns), len(ns)+arr.shape[1]))
            parts.append(arr); ns.extend(labels)
        add('event',one,['event='+c for c in classes])
        for c, values in schema['categories'].items():
            vals=s[c].astype(str).to_numpy()
            add('context',np.column_stack([vals==v for v in values]),[c+'='+v for v in values])
        numeric=s[schema['numeric']].to_numpy(dtype=np.float32)
        add('sensor',numeric,schema['numeric'])
        add('sensor',~np.isfinite(numeric),['missing_'+c for c in schema['numeric']])
        gap=np.diff(s.timestamp.to_numpy(dtype=float),prepend=0)
        add('time',np.column_stack([np.log1p(gap),np.log1p(rolling_mean(gap,8)[:,0]),
                                   np.log1p(s.timestamp),np.log1p(s.event_index)]),
            ['log_gap','log_mean_gap8','log_elapsed_time','log_event_index'])
        delta=np.vstack([np.full(numeric.shape[1],np.nan),np.diff(numeric,axis=0)])
        add('history',delta,['delta_'+c for c in schema['numeric']])
        add('history',rolling_mean(numeric,8),['mean8_'+c for c in schema['numeric']])
        add('history',rolling_mean(one,8),['freq8_'+c for c in classes])
        add('history',rolling_mean(one,32),['freq32_'+c for c in classes])
        xs.append(np.concatenate(parts,axis=1));es.append(ev);ids.append(str(sid))
        if not names: names,groups=ns,gs
    return xs,es,ids,names,groups

def fit_scaler(xs, train_idx, groups):
    a=np.concatenate([xs[i][:-1] for i in train_idx])
    med=np.nanmedian(a,axis=0)
    med=np.nan_to_num(med).astype(np.float32)
    a=np.where(np.isfinite(a),a,med)
    mean=a.mean(axis=0,dtype=np.float64).astype(np.float32)
    std=a.std(axis=0,dtype=np.float64).astype(np.float32)
    std[std<1e-6]=1
    # Keep categorical indicators and event channels as original 0/1 values.
    cat=groups['event']+groups['context']
    mean[cat]=0;std[cat]=1
    return {'median':med,'mean':mean,'std':std}

def apply_scaler(xs,scaler):
    return [((np.where(np.isfinite(a),a,scaler['median'])-scaler['mean'])/scaler['std']).astype(np.float32) for a in xs]

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def prepare(data_dir,output,full=False):
    train_path=Path(data_dir)/'eventflow_train.csv'
    df=pd.read_csv(train_path)
    ids=sorted(df.sequence_id.unique())
    tr,va=train_test_split(np.arange(len(ids)),test_size=.2,random_state=SEED)
    tr=np.sort(tr);va=np.sort(va)
    local=df[df.sequence_id.isin([ids[i] for i in tr])]
    schema=schema_from_train(local)
    xs,es,ids,names,groups=raw_features(df,schema)
    scaler=fit_scaler(xs,np.arange(len(ids)) if full else tr,groups)
    X=apply_scaler(xs,scaler)
    rng=np.random.default_rng(SEED)
    cutoffs={str(int(i)):int(rng.integers(90,min(250,len(es[i])-20)+1)) for i in va}
    bundle={'X':X,'events':es,'ids':ids,'train_idx':tr,'val_idx':va,'cutoffs':cutoffs,
            'feature_names':names,'classes':schema['classes'],'groups':groups,'schema':schema,'scaler':scaler,'seed':SEED}
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,output,compress=0)
    res=Path('results');res.mkdir(exist_ok=True)
    if not full:
        lengths=df.groupby('sequence_id').size()
        summary={'rows':len(df),'systems':len(ids),'lengths':lengths.describe().to_dict(),
                 'class_counts':df.event_type.value_counts().to_dict(),
                 'missing_fraction':df.isna().mean().to_dict(),'features':len(names),
                 'group_sizes':{k:len(v) for k,v in groups.items()},'n_train':len(tr),'n_val':len(va),
                 'sha256_train':sha256(train_path),'seed':SEED,'python':platform.python_version()}
        (res/'data_summary.json').write_text(json.dumps(summary,indent=2))
        pd.DataFrame({'sequence_id':[ids[i] for i in va],'cutoff':[cutoffs[str(i)] for i in va]}).to_csv(res/'validation_cutoffs.csv',index=False)
        (res/'split.json').write_text(json.dumps({'seed':SEED,'train_ids':[ids[i] for i in tr],'val_ids':[ids[i] for i in va]},indent=2))
        (res/'feature_names.json').write_text(json.dumps(dict(zip(names,[next(g for g,idx in groups.items() if i in idx) for i in range(len(names))])),indent=2))
    print(f'Prepared {len(ids)} systems, {len(names)} features; train={len(tr)}, validation={len(va)}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default='data');p.add_argument('--output',default='data/prepared.joblib');p.add_argument('--full',action='store_true')
    a=p.parse_args();prepare(a.data_dir,a.output,a.full)
