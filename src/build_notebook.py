"""Build and execute the notebook with actual model replay, reports and embedded figures."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 19 — Plant Disease Detection
**Phase 21 | Advanced data science portfolio | Python · Computer Vision · CNN · TensorFlow/Keras · Transfer Learning**

**Problem:** Suggest one of three potato leaf labels (early blight, healthy, late blight) from a single centered leaf image. Compare an image-agnostic baseline to a scratch convolutional model and genuine pretrained MobileNetV2. Use original leaf identity to prevent same-leaf split leakage and validation-only checkpoint selection. This is an offline controlled image benchmark, not a validated agronomic diagnostic system.

**Source:** PlantVillage ([original color images and leaf grouping](https://github.com/spMohanty/PlantVillage-Dataset), [dataset card and CC BY-SA 3.0](https://huggingface.co/datasets/mohanty/PlantVillage), [paper](https://doi.org/10.3389/fpls.2016.01419)). Scope is all 2,152 original potato images in three classes, not the entire multicrop collection. All original JPEG bytes were matched to upstream Git SHA-1 blob IDs. All required source JPEGs, original group map, pretrained weights and trained checkpoints are included. Set RETRAIN=True to rebuild all results; default replays the supplied models."""),
code("""from pathlib import Path
import sys,json
ROOT=Path.cwd()
if not (ROOT/'src').exists():ROOT=ROOT.parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import display, Image
from prepare import prepare, CLASS_NAMES
from verify_sources import verify
from model import train, predict
from group_evaluation import main as group_evaluation
from visualize import main as charts
from explain import main as explain
from summarize import main as summarize
from predict import classify,replay,load_selected
RETRAIN=False
if RETRAIN:
    prepare()
    train(cnn_epochs=10,head_epochs=8,fine_epochs=4)
    group_evaluation()
    charts()
    explain()
    summarize()
P=ROOT/'reports'; D=ROOT/'data/processed'
def table(name):display(pd.read_csv(P/name))
def chart(name):display(Image(filename=str(P/'figures'/name)))
print('TensorFlow',tf.__version__,'NumPy',np.__version__)
print(verify())
audit=json.loads((D/'data_audit.json').read_text())
d=np.load(D/'potato_leaf_splits.npz',allow_pickle=False)
meta=json.loads((ROOT/'models/model_metadata.json').read_text())
display(pd.Series(audit).to_frame('value'))"""),
md("""## 1. Original images, labels and split integrity
Source images are 256×256 color photographs. All were EXIF-transposed, converted to RGB and Lanczos resized to 96×96. The original JPEGs are retained; no synthesized or republished augmentation copies are used. In the source metadata there are four photographs per leaf; grouping by original leaf prevents the same leaf appearing in multiple splits. Union exact original and resized pixel duplicates (none found) with leaf groups for leakage control. Train/validation/test contain 323/108/107 groups respectively. Groups are class-specific, but farm/plant/date independence is not guaranteed."""),
code("""manifest=pd.read_csv(D/'image_manifest.csv.gz')
display(manifest[['row_id','original_label','leaf_group','split_group','split','width','height','pixel_sha256']].head())
display(pd.read_csv(D/'class_counts.csv'))
for s in ['train','val','test']:
    print(s,d['x_'+s].shape,d['x_'+s].dtype,np.bincount(d['y_'+s]))
for c in ['leaf_group','split_group','pixel_sha256','resized_sha256']:
    assert manifest.groupby(c).split.nunique().max()==1
print('Source leaf and exact-pixel separation checks: PASS')
chart('01_real_leaf_examples.png')
chart('02_group_disjoint_splits.png')
chart('03_color_eda.png')"""),
md("""## 2. Class imbalance and candidate models
The supplied data has 1,000 photos each for early and late blight but only 152 healthy photos. The class-prior baseline uses only training class proportions. The three learned models train with class weights N/(3 × training class count), sparse categorical cross-entropy, Adam, and training-only random flips/rotations/zoom. Validation/test loss is unweighted and augmentation is off. The scratch CNN uses strided conv, normalization, pooling and a dense head.
 
The first validation-only scratch trial had unstable validation performance while training accuracy improved; it was aborted before test evaluation. Reduced BN momentum to 0.85 and delayed early stopping; the original log is preserved. This is a documented validation-driven revision, not test tuning.

The MobileNetV2 backbone (alpha 0.5, 96×96) initializes from the included official ImageNet weights. Its internal scaling is pixels/127.5 − 1. The first transfer phase trains only the dense head. A second phase initializes from the best frozen checkpoint and unfreezes the last 25 backbone layers excluding batch normalization, using low learning rate and fixed inference-mode BN. The original weights are supplied so retraining does not require a second model download."""),
code("""print('Class weights:',meta['class_weights'])
print('ImageNet source:',meta['pretrained_source'])
print('Initial weight SHA256:',meta['weights_sha256'])
scratch=tf.keras.models.load_model(ROOT/'models/scratch_cnn.keras')
frozen=tf.keras.models.load_model(ROOT/'models/mobilenet_frozen.keras')
fine=tf.keras.models.load_model(ROOT/'models/mobilenet_finetuned.keras')
display(pd.DataFrame([{'model':key,'parameters':m.count_params(),'trainable_parameters':sum(int(np.prod(w.shape)) for w in m.trainable_weights),'input':str(m.input_shape),'output':str(m.output_shape)} for key,m in [('Scratch CNN',scratch),('MobileNetV2 frozen',frozen),('MobileNetV2 fine-tuned',fine)]]))
scratch.summary()
frozen.summary()
fine.summary()"""),
md("""## 3. Actual training history and validation choice
Choose the best epoch within each phase by validation macro F1. Compare three saved candidates on validation only, with fewer parameters and then model name as exact-tie breakers. Training accuracy is unweighted; training loss uses sample weights, so it is not directly equivalent to unweighted validation loss. The scratch, frozen and fine-tuned phases have independent epoch counters."""),
code("""display(pd.read_csv(P/'training_history.csv').round(5))
table('validation_metrics.csv')
print('Selected model:',meta['selected_model'])
print('Recorded training seconds:',meta['training_seconds'])
chart('04_training_histories.png')"""),
md("""## 4. Held-out image performance
Accuracy is overall image correctness; macro F1 weights each class equally; balanced accuracy averages recall. Healthy recall is especially informative because healthy images are the minority. Binary disease recall treats either early or late blight prediction as disease positive, which is not equal to correct subtype detection. No test result is used for model selection. The remaining 428 photos belong to 107 held-out leaves; observations of one leaf are correlated."""),
code("""table('test_metrics.csv')
selected=meta['selected_model']
display(pd.read_csv(P/f'{selected}_classification_report.csv',index_col=0).round(4))
display(pd.read_csv(P/f'{selected}_confusion_matrix.csv',index_col=0))
chart('05_model_comparison.png')
chart('06_confusion_matrix.png')
chart('07_class_performance.png')"""),
md("""## 5. Group-level secondary analysis
Average the three predicted probabilities across the four photos belonging to each held-out leaf group, take argmax, and compute group-level macro F1/accuracy. This is a secondary descriptive evaluation; groups are leaves defined by the source map, not proven independent farms or plants. Group aggregation is not used for model selection."""),
code("""table('leaf_group_test_metrics.csv')
display(pd.read_csv(P/'selected_leaf_group_predictions.csv').head(10))
display(pd.read_csv(P/'selected_leaf_group_confusion_matrix.csv',index_col=0))"""),
md("""## 6. Error analysis and confidence
Review errors class by class rather than treating overall accuracy as sufficient. Reliability analysis compares mean max softmax probability and observed classification accuracy within ten equal-width bins. Expected calibration error is descriptive, not certainty. Grad-CAM demonstrates coarse association of spatial MobileNet final features with the predicted-class logit; the native map is 3×3 and visually upsampled, so it cannot be interpreted as accurate lesion localization or causality."""),
code("""predictions=pd.read_csv(P/'test_predictions.csv')
display(predictions.iloc[:12,:10])
display(pd.read_csv(P/'calibration.csv').round(4))
print('ECE:',meta['ece'])
chart('08_confidence_calibration.png')
chart('09_correct_predictions.png')
chart('10_incorrect_predictions.png')
chart('12_gradcam.png')"""),
md("""## 7. Practical offline inference
The CLI receives a leaf photo, converts it to RGB and resizes it, then returns class probabilities from the selected checkpoint. Example JPEGs are unchanged originals from the held-out test groups. These are controlled images; unknown diseases, mixed infections, non-potato plants, real smartphone images and field backgrounds were not tested. Do not use predictions as treatment or diagnosis."""),
code("""display(pd.read_csv(ROOT/'examples/example_predictions.csv'))
print(json.dumps(classify(ROOT/'examples/class_00.jpg'),indent=2))
result=replay();print(result)
row=pd.read_csv(P/'test_metrics.csv').query('model == @selected').iloc[0]
assert np.isclose(result['accuracy'],row.accuracy)
assert len(predictions)==428 and predictions.correct.sum()==round(row.accuracy*428)
assert audit['test_groups']==107 and audit['group_overlap']==0
print('All notebook reconciliation checks: PASS')
chart('11_plant_disease_overview.png')"""),
md("""## 8. Conclusion and next steps
The best checkpoint is an offline portfolio benchmark only. Collect independently labeled field photos across farms, plants, seasons, cultivars, lighting and camera equipment. Validate unknown categories, abiotic stress, mixed infections and out-of-distribution examples; group splits by plant/farm/date, then assess calibration, review and rejection rules on independent development data. Real disease diagnosis and treatment should involve appropriate agricultural expertise.

The complete ZIP includes full original potato-color subset, source hashes/group metadata, 96×96 processed arrays, three trained Keras checkpoints, initial ImageNet weights, reproducible pipeline, actual executed notebook/HTML, 12 charts, metrics and group-level reports, source-photo examples, documentation and tests.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Plant_Disease_Detection.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Plant_Disease_Detection"}})
        (ROOT/"reports/Plant_Disease_Detection.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
