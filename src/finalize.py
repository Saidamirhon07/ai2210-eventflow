"""Freeze local model selection, refit, predict, THEN open official labels."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score
from prepare import raw_features, apply_scaler, sha256

def get_records():
    records=[]
    for r in json.loads(Path('results/classical/experiments.json').read_text()):
        records.append({**r,'name':r['trial_id'],'kind':'classical'})
    for p in sorted(Path('results/deep').glob('*_result.json')):
        r=json.loads(p.read_text())
        records.append({**r,'family':r['architecture'],'kind':'deep',
                        'probability_file':str(p).replace('_result.json','_validation.npz')})
    return records

def freeze():
    records=get_records()
    # Completion guards prevent a partial experiment run from choosing a model.
    names={r['name'] for r in records}
    required={'gru_h32','gru_h64','tcn_h32','tcn_h64','gru_event_only',
              'hgb_no_history','hgb_no_sensor','hgb_no_time','logistic_c0p1','logistic_c1p0'}
    if not required.issubset(names): raise RuntimeError('Missing completed experiments: '+str(required-names))
    chosen=min([r for r in records if r['family'] in {'logistic','hgb','gru','tcn'}],key=lambda r:r['val_log_loss'])
    out=Path('results/final');out.mkdir(parents=True,exist_ok=True)
    records_hash=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if (out/'selection_lock.json').exists():
        lock=json.loads((out/'selection_lock.json').read_text())
        if lock['records_sha256']!=records_hash:raise RuntimeError('Experiment records changed after selection was locked')
        return lock
    lock={'selected_at_utc':datetime.now(timezone.utc).isoformat(),'selection_rule':'Minimum fixed-prefix local validation Log Loss across completed refittable experiments',
          'selected':chosen,'test_labels_accessed_at_selection':False,
          'records_sha256':records_hash}
    (out/'selection_lock.json').write_text(json.dumps(lock,indent=2))
    (out/'all_experiments.json').write_text(json.dumps(records,indent=2))
    pd.DataFrame([{k:r.get(k) for k in ['name','family','kind','feature_set','val_log_loss','val_accuracy','best_epoch','epochs_ran','parameters','fit_seconds','train_seconds']} for r in records]).to_csv('results/experiment_log.csv',index=False)
    print('LOCKED',chosen['name'],chosen['val_log_loss'],flush=True)
    return lock

def run(data_dir='data',bundle_path='data/prepared.joblib'):
    out=Path('results/final');out.mkdir(parents=True,exist_ok=True)
    if (out/'test_metrics.json').exists():
        raise RuntimeError('Final evaluation already exists. Use saved results; do not tune on test outcomes.')
    if (out/'test_evaluation_started.json').exists():
        raise RuntimeError('Test evaluation already began. Recover the existing frozen predictions; do not refit or reselect.')
    lock=freeze();r=lock['selected']
    bundle=joblib.load(bundle_path)
    # Keep the local-training fitted schema and transform fixed, then refit weights
    # on histories from all 6500 project training systems. No test information.
    joblib.dump({'schema':bundle['schema'],'scaler':bundle['scaler'],'feature_names':bundle['feature_names'],
                 'groups':bundle['groups'],'classes':bundle['classes']},out/'preprocessor.joblib',compress=3)
    start=time.perf_counter()
    if r['kind']=='classical':
        from classical import refit, aligned_probabilities
        payload=refit(bundle,r['family'],r['config'],r['columns'],out/'model.joblib')
    else:
        from deep import refit, predict_prob
        model=refit(r['config'],bundle['X'],bundle['events'],r['best_epoch'],out/'model.pt',classes=bundle['classes'])
    refit_seconds=time.perf_counter()-start
    test_path=Path(data_dir)/'eventflow_test.csv'
    frame=pd.read_csv(test_path)
    xs,events,ids,names,_=raw_features(frame,bundle['schema'])
    if names!=bundle['feature_names']:raise ValueError('Feature order changed')
    if set(ids)&set(bundle['ids']):raise ValueError('Training/test systems overlap')
    if r['kind']=='classical':
        xs=apply_scaler(xs,bundle['scaler'])
        testx=np.asarray([x[-1,r['columns']] for x in xs])
        prob=aligned_probabilities(payload['model'],testx,len(bundle['classes']))
    else:
        if r.get('event_only'):
            eye=np.eye(len(bundle['classes']),dtype=np.float32);xs=[eye[e] for e in events]
        else:xs=apply_scaler(xs,bundle['scaler'])
        prob=predict_prob(model,xs,feature_columns=r['config'].get('feature_columns'))
    assert np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(1),1,atol=1e-5)
    predictions=pd.DataFrame(prob,columns=bundle['classes']);predictions.insert(0,'sequence_id',ids)
    predictions.to_csv(out/'test_predictions.csv',index=False)
    pred_hash=sha256(out/'test_predictions.csv')
    # This is the FIRST official test-label read anywhere in the pipeline.
    (out/'test_evaluation_started.json').write_text(json.dumps({'prediction_sha256':pred_hash,'started_at_utc':datetime.now(timezone.utc).isoformat()},indent=2))
    label_path=Path(data_dir)/'eventflow_test_labels.csv'
    labels=pd.read_csv(label_path)
    if not labels.sequence_id.is_unique or set(labels.sequence_id)!=set(ids):raise ValueError('Test label IDs mismatch')
    labels=labels.set_index('sequence_id').loc[ids,'next_event']
    y=pd.Categorical(labels,categories=bundle['classes']).codes
    if (y<0).any():raise ValueError('Unknown test label')
    losses=-np.log(np.clip(prob[np.arange(len(y)),y],1e-15,1))
    rng=np.random.default_rng(2210)
    boot=losses[rng.integers(0,len(y),size=(5000,len(y)))].mean(1)
    metrics={'selected_model':r['name'],'test_count':len(y),'log_loss':float(log_loss(y,prob,labels=np.arange(len(bundle['classes'])))),
             'accuracy':float(accuracy_score(y,prob.argmax(1))),'log_loss_ci95':np.quantile(boot,[.025,.975]).tolist(),
             'refit_seconds':refit_seconds,'prediction_sha256_before_labels':pred_hash,
             'evaluation_at_utc':datetime.now(timezone.utc).isoformat(),'test_sha256':sha256(test_path),'test_labels_sha256':sha256(label_path),
             'refit_preprocessing':'Frozen local-training schema and scaling; predictive weights refitted using all training systems',
             'refit_sample_count':payload['sample_count'] if r['kind']=='classical' else sum(len(e)-1 for e in bundle['events'])}
    (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(out/'test_evaluation.npz',probabilities=prob,targets=y,ids=np.array(ids),
                        lengths=np.array([len(e) for e in events]),previous_event=np.array([e[-1] for e in events]))
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',default='data');parser.add_argument('--bundle',default='data/prepared.joblib')
    a=parser.parse_args();run(a.data_dir,a.bundle)
