# Phase 21 · Project 19 — Plant Disease Detection

## Project Results

### Plant Disease Classification

![Plant Disease Predictions](reports/figures/11_plant_disease_overview.png)

## Streamlit Live Application

https://wkpcfxu35vpekek98wa9wm.streamlit.app/

**Advanced | Python · Computer Vision · CNN · TensorFlow/Keras · Transfer Learning**

## Objective
Classify original potato leaf images into early blight, healthy or late blight. Compare a class-prior baseline, a scratch CNN, an ImageNet MobileNetV2 feature extractor and fine-tuned MobileNetV2. Keep views of the same leaf in one split and select using validation macro F1 (not test accuracy). This is an offline learning benchmark, not a farm diagnostic tool.

## Start here
- Extract the outer project ZIP. Everything required to view, replay and retrain this scoped project is included (original data and initial ImageNet weights are local; Python dependencies must be installed).
- Open reports/Plant_Disease_Detection.html in a browser to see the executed notebook without running Python.
- Open reports/figures/11_plant_disease_overview.png for the dashboard.
- Read reports/FINDINGS.md, MODEL_CARD.md and data/README.md.

## Windows PowerShell (Python 3.12 recommended)
From the extracted project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open notebooks/Plant_Disease_Detection.ipynb and select Run All. The notebook defaults to replaying the real trained checkpoints and existing reports. Using the venv's Python directly avoids PowerShell execution-policy and Jupyter PATH issues. TensorFlow 2.20.0 is CPU-only on native Windows; platform wheels and Python version must be compatible.

Linux/macOS equivalent:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

## Predict a real leaf image
```powershell
.\.venv\Scripts\python.exe src/predict.py --image examples/class_00.jpg
.\.venv\Scripts\python.exe src/predict.py --replay
```
The CLI returns all three class scores; the replay verifies numerical agreement on all 428 held-out images. Input converted to RGB, EXIF corrected and resized to 96×96 using Pillow Lanczos; model contains its own scaling. These predictions do not establish a field diagnosis.

## Rebuild from source and run tests
```powershell
.\.venv\Scripts\python.exe src/verify_sources.py
.\.venv\Scripts\python.exe run_project.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/build_notebook.py --execute
```
The default maximum epoch counts are 10 scratch, 8 frozen, 4 fine-tune. Early stopping can shorten fit; retraining may take several minutes or longer. The original validation-only trial with default BN momentum collapsed to an all-one-class predictor; before any test scoring, normalization momentum was reduced to 0.85 and patience delayed to allow training. The initial aborted trial log is retained as evidence. Fixed seed 42; exact values may differ across hardware/platform/TF. Retraining overwrites model and report artifacts; retain the original ZIP. Refresh the notebook after retraining. If external Jupyter kernel sockets are unavailable use --execute --in-process for the included notebook builder.

## Project files
```
README.md / MODEL_CARD.md
requirements.txt
run_project.py
data/
  README.md                     Source, attribution, data dictionary
  original/                     Authentic 2,152 JPEG subset ZIP, source leaf map, source dataset card
  processed/                    Original manifest, group-disjoint 96×96 RGB arrays, counts and audit
models/
  mobilenet_v2_imagenet_0.5_96_no_top.h5  Original ImageNet backbone weights
  scratch_cnn.keras             Trained scratch CNN
  mobilenet_frozen.keras        Frozen-backbone checkpoint
  mobilenet_finetuned.keras     Fine-tuned checkpoint initialized from best frozen phase
  *_architecture.txt            Model summaries
  model_metadata.json          Model-selection rule and provenance
notebooks/
  Plant_Disease_Detection.ipynb  Executed notebook with real results
src/
  prepare.py                    Verify, load, decode, split, resize
  verify_sources.py             Check every original source Git blob hash
  model.py                      Train, compare, evaluate
  group_evaluation.py           Leaf-level mean-probability evaluation
  visualize.py                  EDA, confusion, confidence, prediction grids
  explain.py                    CNN Grad-CAM illustrations
  predict.py                    Single-image CLI, held-out full replay
  summarize.py                  Result-driven findings report
  build_notebook.py             Notebook builder/exporter
examples/                       Actual original held-out JPEGs and predictions
reports/
  Plant_Disease_Detection.html   Executed notebook, embedded plots
  FINDINGS.md
  training_history.csv / validation_metrics.csv / test_metrics.csv
  *_test_probabilities.npz / *_classification_report.csv / *_confusion_matrix.csv
  test_predictions.csv / calibration.csv
  leaf_group_test_metrics.csv / selected_leaf_group_predictions.csv / selected_leaf_group_confusion_matrix.csv
  initial_validation_trial_log.txt / training_log.txt / test_log.txt / execution_log.txt
  figures/                      12 figures
tests/test_project.py
PROJECT_MANIFEST.sha256
```

## Model approach
- 2,152 genuine original potato-leaf photos: 1,000 early blight, 152 healthy, 1,000 late blight.
- All 538 leaf groups disjoint across training (1,292 photos), validation (432), test (428); exact image overlap audited.
- CNN training-only flips, small rotations and zoom; class weights based on inverse training frequency. Batch norm, pooling, dropout and softmax.
- ImageNet MobileNetV2 alpha 0.5, 96×96: frozen feature extraction, global pooling and a trained head; second phase unfreezes last 25 layers excluding BN (backbone called in inference mode for BN), low learning rate. Internal scale to [-1, 1].
- Validation-based macro F1 selection across three checkpoints; all test results evaluated after selection. The class-prior score is benchmark only.
- Confusion, per-class performance, calibration, leaf-level aggregation and illustrative Grad-CAM.

## Limitations
PlantVillage images come from controlled capture conditions. 428 held-out photos represent 107 leaves; healthy support is just 28 photos from seven leaf groups. This benchmark is not evidence of real-world farm, season, camera, cultivar or geographical generalization. Out-of-distribution plants, mixed infections, abiotic damage and unknown categories are not tested; no pesticide or management recommendations. See MODEL_CARD.
