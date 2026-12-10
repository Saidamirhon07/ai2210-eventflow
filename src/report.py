"""Build a nine-page report from completed, recorded experiments only."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
import math
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT=Path.cwd()
NAVY=colors.HexColor('#173248');TEAL=colors.HexColor('#287C86');GRAY=colors.HexColor('#526170');PALE=colors.HexColor('#EAF1F3')
WIDTH=A4[0]-108
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyEF',fontName='Helvetica',fontSize=10.2,leading=14.0,textColor=NAVY,spaceAfter=8))
styles.add(ParagraphStyle(name='SmallEF',parent=styles['BodyEF'],fontSize=8.7,leading=11.5,spaceAfter=5,textColor=GRAY))
styles.add(ParagraphStyle(name='TableEF',parent=styles['BodyEF'],fontSize=8.8,leading=11.3,spaceAfter=0))
styles.add(ParagraphStyle(name='TableHeadEF',parent=styles['TableEF'],fontName='Helvetica-Bold',textColor=colors.white))
styles.add(ParagraphStyle(name='TitleEF',fontName='Helvetica-Bold',fontSize=20,leading=24,textColor=NAVY,spaceAfter=13))
styles.add(ParagraphStyle(name='SubEF',fontName='Helvetica-Bold',fontSize=11.7,leading=15,textColor=TEAL,spaceBefore=9,spaceAfter=6))
styles.add(ParagraphStyle(name='CoverEF',fontName='Helvetica-Bold',fontSize=38,leading=43,textColor=NAVY,spaceAfter=17))
styles.add(ParagraphStyle(name='KickerEF',fontName='Helvetica-Bold',fontSize=10,leading=14,textColor=TEAL,spaceAfter=9))


def load(p): return json.loads((ROOT/p).read_text())
def para(text,kind='BodyEF'):return Paragraph(text,styles[kind])
def heading(n,title):return [para(f'{n:02d}  /  {title}','TitleEF')]
def fmt(x,n=4):return f'{float(x):.{n}f}'
def pct(x,n=1):return f'{float(x)*100:.{n}f}%'
def esc(x):return escape(str(x))
def label(name):
    mapping={'uniform':'Uniform','transition':'Transition table','logistic_c0p1':'Logistic, C = 0.1','logistic_c1p0':'Logistic, C = 1',
             'hgb_80_15':'HGB, 80 rounds / 15 leaves','hgb_140_31':'HGB, 140 rounds / 31 leaves',
             'hgb_no_history':'HGB, no numeric/event summaries','hgb_no_sensor':'HGB, no numeric measurements','hgb_no_time':'HGB, no time features',
             'gru_h32':'GRU, width 32','gru_h64':'GRU, width 64','tcn_h32':'TCN, width 32','tcn_h64':'TCN, width 64','gru_event_only':'GRU, events only'}
    return mapping.get(name,name)
def table(headers,rows,widths=None):
    data=[[para(esc(v),'TableHeadEF') for v in headers]]+[[para(esc(v),'TableEF') for v in row] for row in rows]
    t=Table(data,colWidths=widths or [WIDTH/len(headers)]*len(headers),hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
                           ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                           ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
                           ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),
                           ('LINEBELOW',(0,0),(-1,0),.4,NAVY)]))
    return t

def figure(path,width=WIDTH,height=None):
    from PIL import Image as PILImage
    p=ROOT/path
    with PILImage.open(p) as im:w,h=im.size
    if height is None:height=width*h/w
    return Image(str(p),width=width,height=height,hAlign='CENTER')


def footer(canvas,doc):
    canvas.saveState();p=doc.page
    if p>1:
        canvas.setStrokeColor(PALE);canvas.setLineWidth(1);canvas.line(54,A4[1]-38,A4[0]-54,A4[1]-38)
        canvas.setFont('Helvetica',8);canvas.setFillColor(GRAY);canvas.drawString(54,A4[1]-29,'AI2210  |  EVENTFLOW')
        canvas.drawRightString(A4[0]-54,A4[1]-29,'EXPERIMENT REPORT')
        canvas.drawString(54,26,'Measured results from the supplied EventFlow data')
        canvas.drawRightString(A4[0]-54,26,f'{p-1} / 7' if p<=8 else 'References')
    else:
        canvas.setFillColor(TEAL);canvas.rect(54,A4[1]-65,72,5,fill=1,stroke=0)
        canvas.setFont('Helvetica',8);canvas.setFillColor(GRAY);canvas.drawString(54,26,'AI2210 - Deep Learning & Neural Networks')
    canvas.restoreState()


def build(output='output/AI2210_EventFlow_Report.pdf'):
    data=load('results/data_summary.json');records=load('results/final/all_experiments.json')
    selected=load('results/final/selection_lock.json')['selected'];test=load('results/final/test_metrics.json')
    gen=load('results/generation/metrics.json');examples=load('results/generation/examples.json');analysis=load('results/analysis/summary.json')
    team=load('config/team.json');byname={r['name']:r for r in records};classes=list(data['class_counts'])
    logistic=min([r for r in records if r['family']=='logistic'],key=lambda r:r['val_log_loss'])
    hgb=min([r for r in records if r['name'] in ['hgb_80_15','hgb_140_31']],key=lambda r:r['val_log_loss'])
    valclass=pd.read_csv(ROOT/'results/analysis/validation_per_class.csv')
    testclass=pd.read_csv(ROOT/'results/analysis/test_per_class.csv')
    testerr=pd.read_csv(ROOT/'results/analysis/test_errors.csv')
    correlations=pd.read_csv(ROOT/'results/analysis/sensor_correlations.csv')
    pair=pd.read_csv(ROOT/'results/analysis/paired_validation_differences.csv')
    sampling=load('results/classical/sampling.json');pages=[]
    context=pd.read_csv(ROOT/'results/analysis/context_sensitivity.csv',dtype={'context_rows':str}).set_index('context_rows')
    improvement=1-selected['val_log_loss']/logistic['val_log_loss']
    ci=test['log_loss_ci95']
    status=not team['team_name'] or len(team['members'])<2 or not team['repository_url']
    cover=[Spacer(1,65),para('TEMPORAL EVENT PREDICTION','KickerEF'),para('EventFlow','CoverEF'),
           para('From operational histories to next-event probabilities','TitleEF'),Spacer(1,14),
           para(f"Selected model: <b>{esc(label(selected['name']))}</b><br/>Validation Log Loss: <b>{fmt(selected['val_log_loss'])}</b><br/>Final test Log Loss: <b>{fmt(test['log_loss'])}</b>",'BodyEF'),
           Spacer(1,35),table(['Submission details','Value'],[
               ['Course','AI2210 - Deep Learning & Neural Networks'],
               ['Team name',team['team_name'] or 'PENDING - add team name'],
               ['Student names',', '.join(team['members']) or 'PENDING - add 2-3 full student names'],
               ['Git repository',team['repository_url'] or 'PENDING - add repository URL'],
               ['Study date',test['evaluation_at_utc'][:10]]], [130,WIDTH-130]),Spacer(1,18)]
    if status:cover.append(para('<b>DRAFT - administrative details pending.</b> Complete the team information and repository URL before submission. The numerical results in this report come from recorded experiments.','SmallEF'))
    cover.append(Spacer(1,35));cover.append(para('Report length: seven content pages. Cover and references are separate.','SmallEF'));pages.append(cover)
    # 1: task, data findings, and motivation
    p=heading(1,'Task and data understanding')
    p += [para('The task is to predict a probability distribution over the next operational event after observing a system history. Each prediction uses only information available at its cutoff. The primary metric is multiclass Log Loss, the mean negative natural logarithm of the probability assigned to the true event. Lower values are better [1, 5]. Equal probability over the 14 classes gives Log Loss ln(14) = 2.6391.'),
          para(f"The supplied training file contains <b>{data['rows']:,} event records from {data['systems']:,} systems</b>, with 14 classes. Training histories contain {int(data['lengths']['min'])}-{int(data['lengths']['max'])} records (mean {data['lengths']['mean']:.1f}). The common test file contains {test['test_count']} observed prefixes. Its labels enter only the final scoring step."),
          figure('results/figures/class_distribution.png',height=205),
          para(f"Figure 1. Training event frequencies. RECOVERY accounts for {pct(data['class_counts']['RECOVERY']/data['rows'])}, while CONTROL_ALERT accounts for {pct(data['class_counts']['CONTROL_ALERT']/data['rows'])}. This imbalance makes accuracy alone an incomplete description of probability quality.",'SmallEF'),
          para('Measurement quality','SubEF'),
          para(f"Fifteen numeric channels contain missing readings, at roughly 1.24%-1.57% per channel. Median imputation avoids discarding complete histories; explicit missingness indicators preserve the possibility that missing values carry information. Category fields and timestamps contain no missing entries."),
          para(f"A 30,000-row sample drawn only from fitting systems gives the strongest absolute numeric correlation between <b>{esc(correlations.iloc[0].feature_a)}</b> and <b>{esc(correlations.iloc[0].feature_b)}</b> (r = {float(correlations.iloc[0].correlation):.3f}). Correlated channels motivate controlled feature removal rather than assuming every sensor contributes independent evidence."),
          para('Why temporal information could help','SubEF'),
          para('The same warning may have different implications after recovery, repeated faults, or a rising measurement trend. The study compares current-record prediction with causal summaries and sequence models, then measures which additions help on held-out systems.')]
    pages.append(p)
    # 2: features and validation
    p=heading(2,'Representation and validation')
    p += [para('Each observed row becomes a 136-dimensional vector. All rolling statistics include the current row and earlier rows only. Numeric transforms use medians, means and standard deviations fitted on supervised rows of the 5,200 fitting systems. Category vocabularies also come from those systems.'),
          table(['Feature group','Count','Representation and reason'],[
              ['Event identity','14','One-hot current event. Establishes the latest system state.'],
              ['Context','22','One-hot subsystem, shift, operator group, device family and firmware channel.'],
              ['Numeric record','34','17 current numeric values, including severity, plus 17 missingness indicators.'],
              ['Time / position','4','log(1 + gap), log(1 + trailing mean gap over 8 rows), log elapsed time and log event index.'],
              ['History','62','17 first differences, 17 trailing numeric means over 8 rows, and 14 event frequencies over each of 8 and 32 rows.']],[95,42,WIDTH-137]),
          para('The first numeric difference is missing and uses the fitting median. Rolling means ignore missing values; an entirely missing window uses the same fitting-only imputation rule. Event indicators remain 0/1. Numeric channels use fixed standardization. No forward fill, backward fill, centered window or future target enters a feature.'),
          para('Validation mirrors one prediction per test system','SubEF'),
          para('A fixed random split (seed 2210) assigns 5,200 entire systems to fitting and 1,300 to validation. For each validation system, one prefix length is drawn uniformly from 90 through min(250, history length minus 20), inclusive. The next event is the target. The retained 20-event suffix supports the separate generation study. Because training histories stop at 250 rows, these validation prefixes stop at 230; they do not cover the longest official 250-row prefixes.'),
          para('Every candidate receives the same validation systems, cutoffs and targets. Longer validation histories receive no extra weight. In training, row t predicts event t + 1 and the final row has no target. Each neural transition receives equal loss weight, so longer fitting histories contribute more training targets.'),
          para('Selection and test separation','SubEF'),
          para('The minimum validation Log Loss chooses the final configuration. A selection record is saved before refitting; predictions are written and hashed before the official test labels are opened. Final refitting uses all 6,500 training systems while retaining the fitting-only feature schema and scaling. The test set supplies no fitted parameter or model-selection decision.')]
    pages.append(p)
    # 3: architectures, optimization and run budget
    p=heading(3,'Models and optimization')
    p += [table(['Approach','Information and mechanism','Strength / limitation'],[
              ['Transition table','Smoothed current-to-next event counts.','Simple; ignores sensors and longer history.'],
              ['Logistic regression','Current record and context; linear class logits.','Fast; no nonlinear or temporal interactions.'],
              ['Histogram gradient boosting','Nonlinear boosted trees on 136 causal features.','Interactions; context depends on summaries.'],
              ['GRU','Input projection, one gated recurrent layer, 14-class head.','Full-prefix state; sequential computation.'],
              ['Causal TCN','4 residual blocks, 2 kernel-3 convolutions each; dilations 1, 2, 4, 8.','Parallel; 61-row feature receptive field.']],[90,223,WIDTH-313]),
          para('The TCN uses left padding and channel-only LayerNorm, so normalization does not mix future events. Its 61-row feature receptive field reaches up to 92 raw event identities through the 32-row frequency summaries. The recurrent and convolutional designs follow standard sequence-modeling ideas [3, 4]; all weights start from scratch.'),
          para('Tuning choices and controls','SubEF'),
          para('Logistic regression compares C = 0.1 and 1 with LBFGS and a 200-iteration cap. HGB compares 80 rounds / 15 leaves with 140 rounds / 31 leaves, using learning rate 0.1, L2 penalty 5 and 63 histogram bins. Internal early stopping is disabled. This capacity comparison does not isolate each hyperparameter.'),
          para('GRU and TCN compare widths 32 and 64 with AdamW, learning rate 0.003, weight decay 0.0001, dropout 0.1, batch size 32 and gradient clipping at norm 1. Training caps at 10 epochs with patience 2 and retains the lowest-validation-loss checkpoint. Padding contributes no loss. The 10-epoch cap bounds compute; improvement at the cap does not establish convergence.'),
          figure('results/figures/learning_curves.png',height=145),
          para(f"Figure 2. Recorded neural validation learning curves. Classical candidates use the same {sampling['sample_count']:,} sampled training transitions; neural candidates use all {sampling['available_train_targets']:,}. These are practical comparisons under stated budgets, not an architecture-only comparison with equal data or compute.",'SmallEF')]
    pages.append(p)
    # 4: measurable comparisons and causal ablations
    p=heading(4,'Results and controlled comparisons')
    comparison=[byname['transition'], logistic, hgb,
                min([r for r in records if r['family']=='gru' and not r.get('event_only')],key=lambda r:r['val_log_loss']),
                min([r for r in records if r['family']=='tcn'],key=lambda r:r['val_log_loss']),
                byname['gru_event_only']]
    comparison.sort(key=lambda r:r['val_log_loss'])
    p += [para('Best main candidate per family, plus the transition and event-only baselines. All candidate results appear in the experiment log.','SmallEF'),
          table(['Model / setting','Validation Log Loss','Accuracy','Best epoch'],[[label(r['name']),fmt(r['val_log_loss']),pct(r['val_accuracy']),str(r.get('best_epoch','-'))] for r in comparison],[238,101,70,WIDTH-409]),
          para(f"The selected pipeline is <b>{esc(label(selected['name']))}</b>, with validation Log Loss {fmt(selected['val_log_loss'])}. Relative to the better current-row logistic candidate, its validation Log Loss is {abs(improvement)*100:.1f}% {'lower' if improvement>=0 else 'higher'}. Final refitting gives test Log Loss <b>{fmt(test['log_loss'])}</b> and accuracy <b>{pct(test['accuracy'])}</b>. A 5,000-resample system bootstrap gives a 95% test Log Loss interval of [{fmt(ci[0])}, {fmt(ci[1])}]."),
          para('Feature ablations at fixed HGB settings','SubEF')]
    abrows=[]
    for n,desc in [('hgb_no_history','Remove numeric/event summaries'),('hgb_no_sensor','Remove all numeric measurements'),('hgb_no_time','Remove time / position features')]:
        rr=byname[n];delta=rr['val_log_loss']-hgb['val_log_loss']
        abrows.append([desc,fmt(rr['val_log_loss']),f'{delta:+.4f}'])
    p += [table(['Change from selected full HGB','Log Loss','Change'],[['Full HGB: '+label(hgb['name']),fmt(hgb['val_log_loss']),'0.0000']]+abrows,[WIDTH-158,84,74]),
          para('Each ablation reuses identical sampled rows, targets, random seed and selected HGB hyperparameters. Positive change means removal worsens prediction. The numeric ablation removes current numeric values, missingness flags, their first differences and rolling means; it also removes severity. Event-frequency history remains. The history ablation retains current values and time features, including the eight-row mean gap.'),
          para('Interpretation','SubEF')]
    parts=[]
    for n,noun in [('hgb_no_history','numeric/event summaries'),('hgb_no_sensor','numeric measurements'),('hgb_no_time','time and position features')]:
        d=byname[n]['val_log_loss']-hgb['val_log_loss'];parts.append(f"Removing {noun} {'increases' if d>=0 else 'reduces'} loss by {abs(d):.4f}")
    p.append(para('. '.join(parts)+'. These single-split HGB effects do not isolate feature contributions within the winning TCN.'))
    large_delta=byname['hgb_140_31']['val_log_loss']-byname['hgb_80_15']['val_log_loss']
    p.append(para(f"The larger HGB setting changes validation loss by {large_delta:+.4f} versus 80 rounds / 15 leaves. {'Extra tree complexity did not help.' if large_delta>0 else 'The larger setting improved this validation score.'} Because rounds and leaf limits change together, this comparison cannot separate their effects.",'SmallEF'))
    pages.append(p)
    # 5: error analysis
    p=heading(5,'Error analysis and probability quality')
    rare=testclass.sort_values('n').head(2);worst=testclass[testclass.n>=10].sort_values('log_loss',ascending=False).head(3)
    p += [para('The final test analysis is descriptive and occurs after model selection. Per-class recall and Log Loss show whether the model misses an event outright or assigns too little probability to plausible outcomes. Rare classes have fewer test observations, so their estimates deserve caution.'),
          figure('results/figures/test_confusion.png',width=WIDTH-65,height=315),
          para('Figure 3. Final test confusion matrix, normalized within each true class. The class table and every individual prediction are included in the repository.','SmallEF'),
          table(['Higher-loss classes (at least 10 cases)','Cases','Log Loss','Recall'],[[r['class'].replace('_',' '),int(r['n']),fmt(r['log_loss']),pct(r['recall'])] for _,r in worst.iterrows()],[WIDTH-187,45,77,65]),
          para(f"The test expected calibration error across 10 confidence bins is {analysis['test']['ece10']:.4f}; {analysis['test']['confident_errors_80pct']} predictions are wrong despite at least 80% confidence. ECE summarizes top-label confidence only and depends on the bins. It complements, rather than replaces, Log Loss."),
          para(f"The highest-loss case is system {esc(testerr.iloc[0].sequence_id)}: the true event is {esc(testerr.iloc[0].true_event.replace('_',' '))}, the predicted class is {esc(testerr.iloc[0].predicted_event.replace('_',' '))}, and the true-class probability is {float(testerr.iloc[0].p_true):.4g}. This example illustrates the heavy penalty for assigning low probability to the realized event."),
          para(f"The least frequent observed test classes include {esc(rare.iloc[0]['class'].replace('_',' '))} ({int(rare.iloc[0]['n'])} cases) and {esc(rare.iloc[1]['class'].replace('_',' '))} ({int(rare.iloc[1]['n'])} cases). No class reweighting or test-based calibration was added after reviewing these errors.",'SmallEF')]
    pages.append(p)
    # 6: generation experiment
    p=heading(6,'Generative sequence study')
    proc=gen['procedure'];m=gen['matched_size'];control=gen['shuffled_real_order_control']
    p += [para(f"A separately trained, event-only width-32 GRU generates {proc['rollouts_per_prefix']} continuations from each of {proc['n_prefixes']} held-out prefixes. Each continuation contains {proc['rollout_length']} sampled events, giving {proc['total_generated_continuations']} sequences and {proc['total_generated_events']:,} events. At every step, the sampled event is appended and the model predicts again. Full-distribution categorical sampling uses temperature 1 and seed 2210, with no greedy or top-k restriction."),
          para(f"The event-only GRU has validation Log Loss {byname['gru_event_only']['val_log_loss']:.4f}, versus {byname['gru_h32']['val_log_loss']:.4f} for the full width-32 GRU. Removing structured inputs also changes parameter count, so this is a joint comparison. Event-only rollouts avoid unavailable future sensors. Prefixes are the first 100 eligible validation systems in sorted order."),
          table(['Diagnostic','Real reference','Generated mean +/- SD'],[
              ['Marginal event JS divergence','0.0000',f"{m['js_event']['mean']:.4f} +/- {m['js_event']['std']:.4f}"],
              ['Bigram JS divergence','0.0000',f"{m['js_bigram']['mean']:.4f} +/- {m['js_bigram']['std']:.4f}"],
              ['Trigram JS divergence','0.0000',f"{m['js_trigram']['mean']:.4f} +/- {m['js_trigram']['std']:.4f}"],
              ['Distinct bigram ratio',fmt(m['distinct_bigram_ratio']['real_reference']),f"{m['distinct_bigram_ratio']['mean']:.4f} +/- {m['distinct_bigram_ratio']['std']:.4f}"],
              ['Distinct trigram ratio',fmt(m['distinct_trigram_ratio']['real_reference']),f"{m['distinct_trigram_ratio']['mean']:.4f} +/- {m['distinct_trigram_ratio']['std']:.4f}"],
              ['Duplicate sequence rate',pct(m['duplicate_sequence_rate']['real_reference']),f"{pct(m['duplicate_sequence_rate']['mean'])} +/- {pct(m['duplicate_sequence_rate']['std'])}"],
              ['Nearest training positional match',fmt(m['nearest_train_positional_similarity_mean']['real_reference']),f"{m['nearest_train_positional_similarity_mean']['mean']:.4f} +/- {m['nearest_train_positional_similarity_mean']['std']:.4f}"]],[210,95,WIDTH-305]),
          para('Each of five matched batches compares 100 generated sequences with the same 100 real suffixes; the table reports the mean and sample SD across batches. SD is not a confidence interval. JS uses natural logarithms and is a divergence, not its square root. N-grams never cross sequence boundaries.','SmallEF')]
    # One full example with a compact, explicit vocabulary.
    codes={'RECOVERY':'REC','MAINTENANCE_CHECK':'MNT','TEMP_WARNING':'TMP','VIBRATION_WARNING':'VIB','COOLING_FAULT':'CFL','COOLING_ACTIVATED':'CON','COMPONENT_REPLACED':'REP','EMERGENCY_STOP':'STP','LOAD_INCREASE':'UP','LOAD_DECREASE':'DN','SENSOR_RESET':'RST','PRESSURE_WARNING':'PRS','ROUTINE_CHECK':'CHK','CONTROL_ALERT':'ALT'}
    ex=examples[0]
    encode=lambda seq:' > '.join(codes.get(e,e) for e in seq)
    p += [para(f"Representative prefix: {esc(ex['sequence_id'])}, {ex['prefix_length']} observed events",'SubEF'),
          table(['Continuation','Full 20-event sequence'],[['Real',encode(ex['real_continuation'])],['Sample 1',encode(ex['sampled_continuations'][0])],['Sample 2',encode(ex['sampled_continuations'][1])]],[70,WIDTH-70]),
          para('Codes: REC recovery; MNT maintenance; TMP temperature warning; VIB vibration warning; CFL cooling fault; CON cooling activated; REP replacement; STP emergency stop; UP/DN load change; RST sensor reset; PRS pressure warning; CHK routine check; ALT control alert.','SmallEF'),
          para(f"Shuffling each real suffix preserves its event counts exactly, yet produces mean bigram JS {control['js_bigram']['mean']:.4f}. The generator's bigram JS is {m['js_bigram']['mean']:.4f}, {'lower' if m['js_bigram']['mean']<control['js_bigram']['mean'] else 'higher'} than that order-destroying control. Marginal agreement alone therefore does not establish sequence quality.",'SmallEF')]
    pages.append(p)
    # 7: synthesis, limits, reproducibility
    p=heading(7,'Conclusions and reproducibility')
    p += [para(f"<b>Frozen-model context sensitivity.</b> The TCN validation loss is {context.loc['full','val_log_loss']:.4f} with the full prefix, {context.loc['32','val_log_loss']:.4f} with its last 32 feature rows, {context.loc['8','val_log_loss']:.4f} with eight, and {context.loc['1','val_log_loss']:.4f} with one. The last 61 rows reproduce full-prefix predictions. Weights and per-row features stay fixed: this tests explicit input context, not retraining or removal of all historical information."),
          para('What the generation study supports','SubEF'),
          para(f"Generated trigram diversity is {m['distinct_trigram_ratio']['mean']:.4f}, versus {m['distinct_trigram_ratio']['real_reference']:.4f} for real suffixes. Local ordering is closer to the real sample than the shuffled control. The displayed rollout differs in regime persistence, which warrants further study. In the displayed {esc(ex['sequence_id'])} example, {ex['real_continuation'].count('RECOVERY')} of 20 real events are RECOVERY, compared with {ex['sampled_continuations'][0].count('RECOVERY')} in the first sample. One stochastic alternative differing from the observed future does not prove that alternative is invalid; longer-range realism needs separate evidence."),
          para(f"Mean within-prefix duplicate rate is {pct(gen['within_prefix_duplicate_rate_mean'])}. Nearest-training positional similarity is {m['nearest_train_positional_similarity_mean']['mean']:.4f} for generated suffixes and {m['nearest_train_positional_similarity_mean']['real_reference']:.4f} for real ones. The exact-match rate is {pct(m['exact_sampled_training_match_rate']['mean'])} against only 5,000 sampled training windows. This limited search does not prove absence of memorization."),
          para('Limits of the conclusions','SubEF'),
          para('One split and one training seed limit generalization of these comparisons. The full-feature GRUs and TCNs improved at the ten-epoch cap; longer training could change rankings. Validation reuse creates selection optimism, and bootstrap intervals omit retraining variability. Classical and neural budgets differ. Twenty-step event-only rollouts do not evaluate sensors or timing. The 100-prefix subset also informs generator epoch selection, so this is not an independent audit. Simulated data do not establish deployment performance.'),
          para('Reproduction and traceability','SubEF'),
          table(['Artifact','Purpose'],[
              ['reproduce.py; README.md; requirements.txt','Run the full workflow in a fresh directory from the supplied data and pinned dependencies.'],
              ['src/; tests/; EventFlow.ipynb','Training, causal checks, no-label inference, generation, analysis and report reproduction.'],
              ['results/; models/','Exact split, cutoffs, configurations, epoch traces, predictions, diagnostics and saved model artifacts.']],[220,WIDTH-220]),
          para(f"The final refit took {test['refit_seconds']/60:.2f} minutes in this execution environment. Runtime varies by hardware and concurrent work; these are not controlled speed comparisons. Full logs retain observed trial times; model parameters and prediction order are explicit. Source and data hashes support identification of the exact inputs and outputs.",'SmallEF'),
          para('Authorship and AI-use disclosure','SubEF'),
          para(esc(team['ai_assistance']),'SmallEF')]
    if status:p.append(para('Before submission, add actual team names, the repository URL and truthful contributions. Every member should be able to explain the complete pipeline.','SmallEF'))
    pages.append(p)
    refs=[para('References','TitleEF'),
          para('[1] AI2210 teaching team. <i>EventFlow: Temporal Event Prediction</i>. Supplied group-project brief, AI2210 - Deep Learning & Neural Networks.'),
          para('[2] AI2210 teaching team. <i>EventFlow - Baseline Template</i>. Supplied Jupyter notebook. Its next-event target shift, grouped validation and current-row logistic workflow form the starting point; the project adds causal features, additional models, generation and experiment records.'),
          para('[3] Bai, S., Kolter, J. Z., and Koltun, V. (2018). <i>An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling</i>. arXiv:1803.01271. <link href="https://arxiv.org/abs/1803.01271" color="#287C86">https://arxiv.org/abs/1803.01271</link>.'),
          para('[4] PyTorch documentation. <i>GRU</i>. API reference for the unidirectional recurrent layer. <link href="https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html" color="#287C86">PyTorch GRU documentation</link>.'),
          para('[5] Scikit-learn documentation. <i>log_loss</i>. API definition and multiclass probability conventions. <link href="https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.log_loss.html" color="#287C86">Scikit-learn Log Loss documentation</link>.'),
          Spacer(1,20),para('Experiment source note','SubEF'),
          para('All numerical findings, figures and generated examples in this report derive from the supplied EventFlow data and the code in this project. External references support definitions and architecture choices; they do not supply evaluation results. No pretrained weights or external training datasets are used.'),
          para('The report builder reads saved experiment tables directly. It does not run model selection or modify any prediction. This separates presentation changes from predictive evaluation.','SmallEF')]
    pages.append(refs)
    story=[]
    for i,p in enumerate(pages):
        if i:story.append(PageBreak())
        story.extend(p)
    output=ROOT/output;output.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=54,rightMargin=54,topMargin=59,bottomMargin=43,
                          title='AI2210 EventFlow - Experiment Report',author=team['team_name'] or 'Team details pending')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    import fitz
    pdf=fitz.open(output)
    if len(pdf)!=9:raise RuntimeError(f'Report has {len(pdf)} pages; expected cover + 7 content + references. Inspect layout.')
    print(f'Created {output} ({len(pdf)} pages)',flush=True)
    return output

if __name__=='__main__':build()
