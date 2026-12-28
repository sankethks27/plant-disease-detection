"""Secondary group-level evaluation by mean probability across photos of a held-out leaf."""
import numpy as np,pandas as pd,json
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from prepare import ROOT,CLASS_NAMES
def main(root=ROOT):
    r=root/'reports';d=np.load(root/'data/processed/potato_leaf_splits.npz')
    frame=pd.read_csv(root/'data/processed/image_manifest.csv.gz').set_index('row_id').loc[d['test_ids']].reset_index()
    assert frame.groupby('split_group').label_id.nunique().max()==1
    selected=json.loads((root/'models/model_metadata.json').read_text())['selected_model']
    prior=np.bincount(d['y_train'],minlength=3)/len(d['y_train'])
    summary=[]
    for key in ['class_prior','scratch_cnn','mobilenet_frozen','mobilenet_finetuned']:
        p=np.broadcast_to(prior,(len(frame),3)) if key=='class_prior' else np.load(r/f'{key}_test_probabilities.npz')['probabilities']
        g=frame[['split_group','label_id']].copy()
        for i in range(3):g[f'p{i}']=p[:,i]
        g=g.groupby('split_group').agg(label_id=('label_id','first'),images=('label_id','size'),p0=('p0','mean'),p1=('p1','mean'),p2=('p2','mean')).reset_index()
        g['prediction']=g[['p0','p1','p2']].to_numpy().argmax(1);g['correct']=g.label_id==g.prediction
        summary.append({'model':key,'leaf_groups':len(g),'correct_groups':int(g.correct.sum()),'group_accuracy':accuracy_score(g.label_id,g.prediction),'group_macro_f1':f1_score(g.label_id,g.prediction,average='macro',labels=range(3),zero_division=0)})
        if key==selected:
            g['actual_class']=g.label_id.map(dict(enumerate(CLASS_NAMES)));g['predicted_class']=g.prediction.map(dict(enumerate(CLASS_NAMES)));g.to_csv(r/'selected_leaf_group_predictions.csv',index=False)
            pd.DataFrame(confusion_matrix(g.label_id,g.prediction,labels=range(3)),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(r/'selected_leaf_group_confusion_matrix.csv')
    s=pd.DataFrame(summary);s.to_csv(r/'leaf_group_test_metrics.csv',index=False);print(s.to_string(index=False))
if __name__=='__main__':main()
