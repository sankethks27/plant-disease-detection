"""Create all project plots, real-image examples, and a professional dashboard."""
import json,zipfile,io
import numpy as np,pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from prepare import ROOT,CLASS_NAMES
INK='#1A3634';GREEN='#267A55';MINT='#53A88C';GOLD='#C99C35';RED='#B95242';GRAY='#657B7A';BLUE='#3178A1'
plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.titleweight':'bold','text.color':INK,'axes.titlecolor':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})
LABELS={'class_prior':'Class prior','scratch_cnn':'Scratch CNN','mobilenet_frozen':'MobileNetV2 frozen','mobilenet_finetuned':'MobileNetV2 fine-tuned'}
COLORS=[GRAY,BLUE,GREEN,GOLD]
def main(root=ROOT):
    r=root/'reports';figs=r/'figures';figs.mkdir(exist_ok=True)
    pp=root/'data/processed';d=np.load(pp/'potato_leaf_splits.npz');x,y,xt,yt=d['x_train'],d['y_train'],d['x_test'],d['y_test']
    frame=pd.read_csv(pp/'image_manifest.csv.gz');counts=pd.read_csv(pp/'class_counts.csv')
    audit=json.loads((pp/'data_audit.json').read_text());meta=json.loads((root/'models/model_metadata.json').read_text());winner=meta['selected_model']
    history=pd.read_csv(r/'training_history.csv');val=pd.read_csv(r/'validation_metrics.csv');scores=pd.read_csv(r/'test_metrics.csv')
    p=np.load(r/f'{winner}_test_probabilities.npz')['probabilities'];pred=p.argmax(1);correct=pred==yt;conf=p.max(1)
    cm=pd.read_csv(r/f'{winner}_confusion_matrix.csv',index_col=0).to_numpy()
    rep=pd.read_csv(r/f'{winner}_classification_report.csv',index_col=0).loc[CLASS_NAMES]
    cal=pd.read_csv(r/'calibration.csv')
    def save(fig,name):
        fig.savefig(figs/name,dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)
    # 3 x 4 original training photos (processed to 96 pixels).
    fig,axes=plt.subplots(3,4,figsize=(12,9))
    for c in range(3):
        for a,i in zip(axes[c],np.flatnonzero(y==c)[:4]):
            a.imshow(x[i]);a.set_title(CLASS_NAMES[c]);a.axis('off')
    fig.suptitle('Original potato leaf photographs | training examples',fontsize=17,fontweight='bold');fig.tight_layout();save(fig,'01_real_leaf_examples.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    piv=counts.pivot(index='class_name',columns='split',values='images').loc[CLASS_NAMES,['train','validation','test']]
    piv.plot.bar(ax=ax[0],color=[GREEN,MINT,GOLD]);ax[0].set_title('Image counts by class and split');ax[0].set_xlabel('');ax[0].tick_params(axis='x',rotation=0);ax[0].legend(frameon=False)
    b=ax[1].barh(['Train','Validation','Test'],[audit[f'{s}_groups'] for s in ['train','validation','test']],color=[GREEN,MINT,GOLD]);ax[1].invert_yaxis();ax[1].bar_label(b,padding=4);ax[1].set_xlim(0,max(b.datavalues)*1.20);ax[1].set_title('Disjoint leaf/duplicate groups')
    fig.tight_layout();save(fig,'02_group_disjoint_splits.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.5));tr=frame[frame.split=='train']
    for c,col in enumerate(['mean_r','mean_g','mean_b']):ax[0].hist(tr[col],alpha=.5,bins=30,color=[RED,GREEN,BLUE][c],label=['Red','Green','Blue'][c]);ax[0].legend(frameon=False)
    ax[0].set(xlabel='Mean channel value (0–255)',ylabel='Training image count',title='Training color distribution')
    values=[tr[tr.class_name==c].mean_g-tr[tr.class_name==c].mean_r for c in CLASS_NAMES]
    ax[1].boxplot(values,tick_labels=CLASS_NAMES,patch_artist=True,boxprops={'facecolor':'#D1E8D8'},showfliers=False);ax[1].set(ylabel='Mean green minus red',title='Exploratory color differences')
    fig.tight_layout();save(fig,'03_color_eda.png')
    fig,axes=plt.subplots(2,3,figsize=(15,7.7),sharex='col')
    for j,key in enumerate(['scratch_cnn','mobilenet_frozen','mobilenet_finetuned']):
        h=history[history.model==key];best=int(val[val.model==key].best_epoch.iloc[0])
        a=axes[0,j];a.plot(h.epoch,h.accuracy,'o-',label='Train acc.',color=BLUE);a.plot(h.epoch,h.val_accuracy,'o-',label='Val acc.',color=GREEN);a.plot(h.epoch,h.val_macro_f1,'o--',label='Val macro F1',color=GOLD);a.axvline(best,ls=':',color=GRAY);a.yaxis.set_major_formatter(PercentFormatter(1));a.set_title(LABELS[key]);a.legend(frameon=False,fontsize=8)
        a=axes[1,j];a.plot(h.epoch,h.loss,'o-',color=BLUE,label='Weighted train loss');a.plot(h.epoch,h.val_loss,'o-',color=GREEN,label='Val loss');a.axvline(best,ls=':',color=GRAY);a.set_xlabel('Epoch within phase');a.set_title('Cross-entropy');a.legend(frameon=False,fontsize=8)
    fig.tight_layout();save(fig,'04_training_histories.png')
    fig,a=plt.subplots(figsize=(11,5.3));i=np.arange(len(scores));b=a.bar(i-.18,scores.accuracy,.36,color=GREEN,label='Accuracy');c=a.bar(i+.18,scores.macro_f1,.36,color=GOLD,label='Macro F1')
    a.bar_label(b,labels=[f'{v:.1%}' for v in scores.accuracy],padding=3,fontsize=9);a.bar_label(c,labels=[f'{v:.3f}' for v in scores.macro_f1],padding=3,fontsize=9);a.set_xticks(i,[LABELS[k] for k in scores.model]);a.set_ylim(0,1.13);a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(frameon=False);a.set_title('Model comparison | held-out leaf groups');save(fig,'05_model_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4.8))
    for a,norm in zip(ax,[False,True]):
        v=cm/cm.sum(1,keepdims=True) if norm else cm;a.imshow(v,cmap='Greens',vmin=0,vmax=1 if norm else cm.max())
        for i in range(3):
            for j in range(3):a.text(j,i,f'{v[i,j]:.1%}' if norm else str(v[i,j]),ha='center',va='center',color='white' if v[i,j]>v.max()*.55 else INK,fontsize=13)
        a.set_xticks(range(3),CLASS_NAMES,rotation=22,ha='right');a.set_yticks(range(3),CLASS_NAMES);a.set(xlabel='Predicted',ylabel='Actual',title='Row-normalized' if norm else 'Counts')
    fig.suptitle(f'{LABELS[winner]} | held-out confusion matrices',fontsize=16,fontweight='bold');fig.tight_layout();save(fig,'06_confusion_matrix.png')
    fig,a=plt.subplots(figsize=(9,4.4));rep[['precision','recall','f1-score']].plot.barh(ax=a,color=[BLUE,GREEN,GOLD]);a.invert_yaxis();a.set_xlim(0,1.02);a.xaxis.set_major_formatter(PercentFormatter(1));a.set_title('Class-wise performance | official source leaf groups held out');a.legend(frameon=False,ncol=3);a.set_ylabel('');save(fig,'07_class_performance.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));a=ax[0];a.plot([0,1],[0,1],'--',color=GRAY,label='Perfect calibration');a.scatter(cal.mean_confidence,cal.accuracy,s=np.sqrt(cal.n)*9,color=GREEN);a.set(xlim=(0,1),ylim=(0,1),xlabel='Mean confidence',ylabel='Observed accuracy',title=f'Reliability | ECE {meta["ece"]:.2%}');a.legend(frameon=False)
    a=ax[1];bins=np.linspace(0,1,21);a.hist(conf[correct],bins=bins,color=GREEN,alpha=.7,label='Correct');a.hist(conf[~correct],bins=bins,color=RED,alpha=.8,label='Incorrect');a.legend(frameon=False);a.set(xlabel='Confidence',ylabel='Test image count',title='Confidence vs correctness');fig.tight_layout();save(fig,'08_confidence_calibration.png')
    def gallery(mask,name,title):
        ids=np.flatnonzero(mask);picked=[int(np.flatnonzero(mask&(yt==c))[0]) for c in range(3) if (mask&(yt==c)).any()]
        picked += [int(i) for i in ids if i not in picked][:12-len(picked)]
        fig,axes=plt.subplots(3,4,figsize=(12,9))
        for a,i in zip(axes.flat,picked):
            a.imshow(xt[i]);a.set_title(f'Actual: {CLASS_NAMES[yt[i]]}\nPred: {CLASS_NAMES[pred[i]]} ({conf[i]:.0%})',color=GREEN if correct[i] else RED,fontsize=10);a.axis('off')
        for a in axes.flat[len(picked):]:a.axis('off')
        fig.suptitle(title,fontsize=16,fontweight='bold');fig.tight_layout();save(fig,name)
    gallery(correct,'09_correct_predictions.png','Correct predictions | real held-out leaves')
    gallery(~correct,'10_incorrect_predictions.png','Misclassified leaves | real held-out leaves')
    # Save unmodified source JPEGs for each class from held-out set, plus one error if available.
    examples=root/'examples';examples.mkdir(exist_ok=True);rows=[]
    manifest=frame.set_index('row_id')
    with zipfile.ZipFile(root/'data/original/PlantVillage_Potato_Original_Color.zip') as z:
        for c in range(3):
            i=int(np.flatnonzero(yt==c)[0]);rid=int(d['test_ids'][i]);member=manifest.loc[rid,'member'];name=f'class_{c:02d}.jpg'
            (examples/name).write_bytes(z.read(member));rows.append({'file':name,'row_id':rid,'actual_class':CLASS_NAMES[c],'predicted_class':CLASS_NAMES[pred[i]],'confidence':conf[i]})
        if (~correct).any():
            i=int(np.flatnonzero(~correct)[0]);rid=int(d['test_ids'][i]);(examples/'error_example.jpg').write_bytes(z.read(manifest.loc[rid,'member']))
            rows.append({'file':'error_example.jpg','row_id':rid,'actual_class':CLASS_NAMES[yt[i]],'predicted_class':CLASS_NAMES[pred[i]],'confidence':conf[i]})
    pd.DataFrame(rows).to_csv(examples/'example_predictions.csv',index=False)
    t=scores[scores.model==winner].iloc[0]
    fig=plt.figure(figsize=(14,9.5));fig.suptitle('POTATO LEAF DISEASE DETECTION',x=.05,y=.97,ha='left',fontsize=25,fontweight='bold');fig.text(.05,.925,f'Project 19  |  PlantVillage color subset  |  {LABELS[winner]}  |  Group-held-out test',fontsize=12,color=GRAY)
    for j,(k,v) in enumerate([('TEST ACCURACY',f'{t.accuracy:.2%}'),('MACRO F1',f'{t.macro_f1:.4f}'),('CORRECT / TEST',f'{correct.sum():,} / {len(yt):,}'),('HEALTHY RECALL',f'{t.healthy_recall:.1%}')]):
        xx=.055+j*.245;fig.text(xx,.875,k,fontsize=10,fontweight='bold',color=GRAY);fig.text(xx,.817,v,fontsize=25,fontweight='bold',color=GREEN if j==0 else INK)
    gs=fig.add_gridspec(2,2,left=.13,right=.97,bottom=.155,top=.75,wspace=.44,hspace=.48)
    a=fig.add_subplot(gs[0,0]);b=a.barh([LABELS[k] for k in scores.model],scores.macro_f1,color=COLORS);a.invert_yaxis();a.bar_label(b,labels=[f'{i:.3f}' for i in scores.macro_f1],padding=3);a.set_xlim(0,1.13);a.set_title('Test macro F1 (all classes)',loc='left')
    a=fig.add_subplot(gs[0,1]);b=a.barh(CLASS_NAMES,rep.recall,color=GREEN);a.invert_yaxis();a.bar_label(b,labels=[f'{i:.1%}' for i in rep.recall],padding=3);a.xaxis.set_major_formatter(PercentFormatter(1));a.set_xlim(0,1.13);a.set_title('Recall by class',loc='left')
    a=fig.add_subplot(gs[1,0]);a.imshow(cm,cmap='Greens');a.set_xticks(range(3),CLASS_NAMES,rotation=18,ha='right');a.set_yticks(range(3),CLASS_NAMES);a.set(xlabel='Predicted',ylabel='Actual',title='Confusion matrix'); 
    for i in range(3):
        for j in range(3):a.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()*.55 else INK,fontsize=12)
    a=fig.add_subplot(gs[1,1]);h=history[history.model==winner];a.plot(h.epoch,h.val_macro_f1,'o-',color=GREEN,label='Validation macro F1');a.plot(h.epoch,h.val_accuracy,'o--',color=GOLD,label='Validation accuracy');a.set_title('Selected phase learning curve',loc='left');a.set_xlabel('Epoch');a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(frameon=False)
    fig.text(.05,.027,'Source: PlantVillage / Mohanty et al. • 2,152 original potato images • Controlled image benchmark, not field diagnosis.',fontsize=10,color=GRAY)
    save(fig,'11_plant_disease_overview.png')
    print('Generated',len(list(figs.glob('*.png'))),'figures and',len(rows),'actual test examples.',flush=True)
if __name__=='__main__':main()
