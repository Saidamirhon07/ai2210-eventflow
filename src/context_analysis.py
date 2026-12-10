"""Fixed-checkpoint context sensitivity. No fitting and no official test access."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from deep import load_checkpoint, predict_prob, seed_everything, logloss

def run():
    seed_everything(2210,threads=1)
    b=joblib.load('data/prepared.joblib')
    checkpoint='results/deep/tcn_h64.pt'
    model,meta=load_checkpoint(checkpoint)
    ix=b['val_idx'];cuts=[b['cutoffs'][str(int(i))] for i in ix]
    prefixes=[b['X'][i][:c] for i,c in zip(ix,cuts)]
    y=np.array([b['events'][i][c] for i,c in zip(ix,cuts)])
    full=predict_prob(model,prefixes)
    records=[];probabilities={}
    for length in [1,8,32,61,None]:
        key='full' if length is None else str(length)
        pred=full if length is None else predict_prob(model,[x[-length:] for x in prefixes])
        if length==61:assert np.allclose(pred,full,atol=1e-5),'TCN receptive-field check failed'
        records.append({'context_rows':key,'val_log_loss':logloss(y,pred),'accuracy':float((pred.argmax(1)==y).mean()),
                        'loss_change_vs_full':logloss(y,pred)-logloss(y,full),'max_probability_change':float(np.max(abs(pred-full)))})
        probabilities['context_'+key]=pred
    out=Path('results/analysis');out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/'context_sensitivity.csv',index=False)
    np.savez_compressed(out/'context_sensitivity.npz',targets=y,sequence_indices=ix,**probabilities)
    (out/'context_procedure.json').write_text(json.dumps({'checkpoint':checkpoint,'retrained':False,'test_data_used':False,
        'features':'All 136 precomputed causal features retained. Only explicit neural input rows are truncated.',
        'interpretation':'Inference-time context sensitivity, not a retrained architecture comparison. Even one input row retains engineered historical summaries.',
        'selection':'Diagnostic only. Does not modify the selected model, weights, hyperparameters, cutoffs or predictions for official evaluation.'},indent=2))
    print(pd.DataFrame(records).to_string(index=False),flush=True)

if __name__=='__main__':run()
