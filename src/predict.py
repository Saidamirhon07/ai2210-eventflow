"""Predict next-event probabilities using the frozen final model; no labels needed."""
from pathlib import Path
import argparse, json
import joblib
import numpy as np
import pandas as pd
from prepare import raw_features,apply_scaler

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--model-dir',default='results/final');p.add_argument('--output',default='predictions.csv')
    a=p.parse_args();folder=Path(a.model_dir)
    preprocessing=joblib.load(folder/'preprocessor.joblib')
    lock=json.loads((folder/'selection_lock.json').read_text())['selected']
    xs,events,ids,names,_=raw_features(pd.read_csv(a.input),preprocessing['schema'])
    assert names==preprocessing['feature_names']
    if lock['kind']=='classical':
        from classical import aligned_probabilities
        payload=joblib.load(folder/'model.joblib');xs=apply_scaler(xs,preprocessing['scaler'])
        x=np.asarray([s[-1,payload['columns']] for s in xs])
        probabilities=aligned_probabilities(payload['model'],x,len(preprocessing['classes']))
    else:
        from deep import load_checkpoint,predict_prob,seed_everything
        seed_everything();model,cp=load_checkpoint(folder/'model.pt')
        if cp['event_only']:
            eye=np.eye(len(preprocessing['classes']),dtype=np.float32);xs=[eye[e] for e in events]
        else:xs=apply_scaler(xs,preprocessing['scaler'])
        probabilities=predict_prob(model,xs,feature_columns=cp['feature_columns'])
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1),1,atol=1e-5)
    frame=pd.DataFrame(probabilities,columns=preprocessing['classes']);frame.insert(0,'sequence_id',ids)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);frame.to_csv(a.output,index=False)
    print('Wrote',len(frame),'probability distributions to',a.output)

if __name__=='__main__':main()
