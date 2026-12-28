"""Generate the findings from actual validation/test outputs."""
import json
import pandas as pd
from prepare import ROOT,CLASS_NAMES
from visualize import LABELS
def main(root=ROOT):
    r=root/'reports';meta=json.loads((root/'models/model_metadata.json').read_text());winner=meta['selected_model'];v=pd.read_csv(r/'validation_metrics.csv');t=pd.read_csv(r/'test_metrics.csv');p=pd.read_csv(r/'test_predictions.csv')
    s=t[t.model==winner].iloc[0];cnn=t[t.model=='scratch_cnn'].iloc[0];rep=pd.read_csv(r/f'{winner}_classification_report.csv',index_col=0).loc[CLASS_NAMES]
    rows='\n'.join(f"| {LABELS[i.model]} | {i.accuracy:.2%} | {i.macro_f1:.4f} | {i.healthy_recall:.2%} | {i.disease_recall:.2%} |" for i in t.itertuples())
    val='\n'.join(f"| {LABELS[i.model]} | {i.accuracy:.2%} | {i.macro_f1:.4f} | {i.best_epoch} | {i.trainable_parameters:,} |" for i in v.itertuples())
    cls='\n'.join(f"| {name} | {i.precision:.3f} | {i.recall:.3f} | {i['f1-score']:.3f} | {int(i.support)} |" for name,i in rep.iterrows())
    groups=pd.read_csv(r/'leaf_group_test_metrics.csv');g=groups[groups.model==winner].iloc[0]
    cm=pd.read_csv(r/f'{winner}_confusion_matrix.csv',index_col=0)
    errs=sorted([(a,b,int(cm.loc[a,b])) for a in CLASS_NAMES for b in CLASS_NAMES if a!=b],key=lambda x:x[2],reverse=True)
    lines='\n'.join(f'- {a} → {b}: {n} images' for a,b,n in errs if n)
    info=f"""# Findings — Plant Disease Detection

## Executive summary
**{LABELS[winner]}** was selected using maximum validation macro F1. On the independent held-out leaf groups, the fixed classifier got **{p.correct.sum():,} of {len(p):,} images correct ({s.accuracy:.2%})**, macro F1 **{s.macro_f1:.4f}** and healthy recall **{s.healthy_recall:.2%}**. Image accuracy is not leaf-level accuracy. The test set comprises 107 leaf groups, each with multiple photographs; these are correlated observations, not 428 independent plants.

## Validation-only selection
| Model | Val accuracy | Val macro F1 | Best epoch within phase | Trainable params |
|---|---:|---:|---:|---:|
{val}

All model choices and checkpoints were frozen before test evaluation; the fine-tuned phase initialized from the best frozen-phase checkpoint.

## Held-out performance
| Model | Accuracy | Macro F1 | Healthy recall | Disease recall (either blight) |
|---|---:|---:|---:|---:|
{rows}

Selected minus scratch CNN macro F1 = {s.macro_f1-cnn.macro_f1:+.4f}. The class-prior baseline is a majority/constant class predictor; it cannot identify healthy leaves. Class imbalance makes macro F1 and minority-class recall critical.

## Secondary leaf-group evaluation
After averaging probabilities over all photos of each held-out leaf, the selected checkpoint correctly classified **{int(g.correct_groups)}/{int(g.leaf_groups)} groups ({g.group_accuracy:.2%})**, macro F1 **{g.group_macro_f1:.4f}**. Group-level results are secondary and were not used for checkpoint or model selection. They assume four views of a leaf are available.

## Selected-model class report
| Class | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
{cls}

Directed errors:
{lines or 'No errors in this particular holdout.'}

Test expected calibration error (10 equal-width confidence bins): **{meta['ece']:.2%}**. Mean softmax confidence: {meta['mean_test_confidence']:.2%}. Neither is a guarantee of field diagnostic validity. Test images are from controlled backgrounds and grouped by the source leaf metadata. There is no evidence about unseen farms, seasons or camera conditions; confidence thresholds require independent validation. Grad-CAM is illustrative and coarse, not lesion segmentation or causal reasoning.

## Practical next steps
- Collect independent field photographs with reliable expert/laboratory labels and group by plant, farm, date and capture session.
- Evaluate unknown conditions, other crops, normal aging, abiotic stress, mixed infections and out-of-distribution data independently.
- Consider human agronomy review and calibration on external development data, with uncertainty/rejection policies evaluated before real use.
- Do not use this benchmark as a diagnosis, pesticide recommendation, or treatment decision.

## Scope and provenance
All 2,152 authentic original color potato images from PlantVillage (1000 early blight, 152 healthy, 1000 late blight) were verified byte-for-byte against original Git blob hashes. Leaf groups and exact-pixel hashes were used to split; all 538 source leaf groups are disjoint across train/val/test. Source images and metadata are bundled along with the initial ImageNet weights, all checkpoints, training code, executed notebook, prediction outputs and reports.
"""
    (r/'FINDINGS.md').write_text(info, encoding='utf-8');print(info,flush=True)
if __name__=='__main__':main()
