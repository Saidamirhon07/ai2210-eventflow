"""Reproduce error tables, intervals, figures and descriptive training analysis."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
OUT=Path('results/analysis');FIG=Path('results/figures')

def error_tables(y,p,ids,classes,split,extra=None):
    losses=-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1));pred=p.argmax(1);confidence=p.max(1)
    per=[]
    for c,name in enumerate(classes):
        mask=y==c
        per.append({'class':name,'n':int(mask.sum()),'log_loss':float(losses[mask].mean()) if mask.any() else None,
                    'recall':float((pred[mask]==c).mean()) if mask.any() else None})
    pd.DataFrame(per).to_csv(OUT/f'{split}_per_class.csv',index=False)
    rows=pd.DataFrame({'sequence_id':ids,'true_event':np.array(classes)[y],'predicted_event':np.array(classes)[pred],
                       'p_true':p[np.arange(len(y)),y],'confidence':confidence,'log_loss':losses})
    rows.sort_values('log_loss',ascending=False).to_csv(OUT/f'{split}_errors.csv',index=False)
    bins=[]
    bin_index=np.minimum(np.floor(confidence*10).astype(int),9)
    for k in range(10):
        mask=bin_index==k
        if mask.any():bins.append({'confidence_bin':k/10,'n':int(mask.sum()),'mean_confidence':float(confidence[mask].mean()),'accuracy':float((pred[mask]==y[mask]).mean())})
    pd.DataFrame(bins).to_csv(OUT/f'{split}_calibration.csv',index=False)
    ece=sum(b['n']/len(y)*abs(b['mean_confidence']-b['accuracy']) for b in bins)
    summary={'ece10':ece,'confident_errors_80pct':int(((pred!=y)&(confidence>=.8)).sum()),'mean_confidence':float(confidence.mean())}
    if extra:
        lengths=extra['lengths'];length_rows=[]
        for low,high in [(90,129),(130,169),(170,209),(210,250)]:
            m=(lengths>=low)&(lengths<=high)
            if m.any():length_rows.append({'length':f'{low}-{high}','n':int(m.sum()),'log_loss':float(losses[m].mean()),'accuracy':float((pred[m]==y[m]).mean())})
        pd.DataFrame(length_rows).to_csv(OUT/f'{split}_lengths.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,5.8));cm=confusion_matrix(y,pred,labels=np.arange(len(classes)),normalize='true')
    im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=1);ax.set_xticks(range(len(classes)),[c.replace('_',' ') for c in classes],rotation=90,fontsize=6.5);ax.set_yticks(range(len(classes)),[c.replace('_',' ') for c in classes],fontsize=6.5)
    ax.set(xlabel='Predicted event',ylabel='True event',title=f'{split.title()} confusion matrix (row-normalized)');fig.colorbar(im,ax=ax,shrink=.7);fig.tight_layout();fig.savefig(FIG/f'{split}_confusion.png');plt.close(fig)
    return summary

def run():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    b=joblib.load('data/prepared.joblib');classes=b['classes']
    summary=json.loads(Path('results/data_summary.json').read_text())
    counts=summary['class_counts']
    fig,ax=plt.subplots(figsize=(7,3));items=sorted(counts.items(),key=lambda x:x[1]);ax.barh([n.replace('_',' ') for n,v in items],[v/summary['rows']*100 for n,v in items],color='#277c87');ax.set_xlabel('Share of training events (%)');ax.tick_params(axis='y',labelsize=7);fig.tight_layout();fig.savefig(FIG/'class_distribution.png');plt.close(fig)
    rng=np.random.default_rng(2210)
    from classical import make_training
    x,_,_=make_training(b,list(range(len(b['feature_names']))),max_samples=30000)
    idx=[i for i,n in enumerate(b['feature_names']) if i in b['groups']['sensor'] and not n.startswith('missing_')]
    corr=np.corrcoef(x[:,idx],rowvar=False);pairs=[]
    for i in range(len(idx)):
        for j in range(i):pairs.append({'feature_a':b['feature_names'][idx[i]],'feature_b':b['feature_names'][idx[j]],'correlation':float(corr[i,j])})
    pd.DataFrame(pairs).sort_values('correlation',key=abs,ascending=False).to_csv(OUT/'sensor_correlations.csv',index=False)
    records=json.loads(Path('results/final/all_experiments.json').read_text());selected=json.loads(Path('results/final/selection_lock.json').read_text())['selected']
    probs=np.load(selected['probability_file']);p=probs['probabilities'];y=probs['y'] if 'y' in probs else probs['targets'];ids=np.array(b['ids'])[b['val_idx']]
    summaries={'validation':error_tables(y,p,ids,classes,'validation')}
    comparisons=[]
    for r in records:
        q=np.load(r['probability_file']);qp=q['probabilities'];qy=q['y'] if 'y' in q else q['targets'];assert np.array_equal(y,qy)
        if 'ids' in q:assert np.array_equal(ids,q['ids'])
        else:
            assert np.array_equal(b['val_idx'],q['sequence_indices'])
            assert np.array_equal([b['cutoffs'][str(int(i))] for i in b['val_idx']],q['cutoffs'])
        diff=-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1))+np.log(np.clip(qp[np.arange(len(y)),y],1e-15,1))
        boots=diff[rng.integers(0,len(y),size=(3000,len(y)))].mean(1)
        comparisons.append({'selected_minus':r['name'],'difference':float(diff.mean()),'ci_low':float(np.quantile(boots,.025)),'ci_high':float(np.quantile(boots,.975))})
    pd.DataFrame(comparisons).to_csv(OUT/'paired_validation_differences.csv',index=False)
    if Path('results/final/test_evaluation.npz').exists():
        test=np.load('results/final/test_evaluation.npz');summaries['test']=error_tables(test['targets'],test['probabilities'],test['ids'],classes,'test',extra={'lengths':test['lengths']})
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2))
    main=[r for r in records if r['name'] in ['transition','logistic_c0p1','logistic_c1p0','hgb_80_15','hgb_140_31','gru_h32','gru_h64','tcn_h32','tcn_h64','gru_event_only']]
    fig,ax=plt.subplots(figsize=(7,3.1));main=sorted(main,key=lambda r:r['val_log_loss'],reverse=True);ax.barh([r['name'] for r in main],[r['val_log_loss'] for r in main],color=['#b08040' if r['name']==selected['name'] else '#277c87' for r in main]);ax.set(xlabel='Validation Log Loss (lower is better)',xlim=(0,max(r['val_log_loss'] for r in main)*1.15));
    for i,r in enumerate(main):ax.text(r['val_log_loss']+.015,i,f"{r['val_log_loss']:.3f}",va='center',fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'model_comparison.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,2.8))
    for path in sorted(Path('results/deep').glob('*_epochs.json')):
        if 'event_only' in path.name:continue
        logs=json.loads(path.read_text());ax.plot([r['epoch'] for r in logs],[r['val_log_loss'] for r in logs],marker='.',label=path.name.replace('_epochs.json',''))
    ax.set(xlabel='Epoch',ylabel='Validation Log Loss');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(FIG/'learning_curves.png');plt.close(fig)
    print('Analysis tables and figures complete.',flush=True)

if __name__=='__main__':run()
