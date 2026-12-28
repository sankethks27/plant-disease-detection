# Model card — potato leaf classifier

## Intended use
A learning/portfolio benchmark for the three potato categories in PlantVillage (early blight, healthy, late blight). Model outputs are suggestions conditional on this dataset. Not validated for field diagnosis or treatment planning.

## Dataset and model provenance
Original source PlantVillage/Mohanty et al. (2016), all 2,152 original color potato photographs, exact byte hash verification against upstream Git blob identifiers. 538 leaf groups, held-out groups: 323 train, 108 validation, 107 test. CC BY-SA 3.0 source attribution in data/README.md. No source augmentation copies used. Input 96×96×3 uint8 RGB, source images Lanczos-resized. Class IDs: 0 Early blight; 1 Healthy; 2 Late blight.

Architectures: scratch CNN with strided convolutions, BN (momentum .85), ReLU, pooling, global average pooling, dropout. ImageNet-pretrained MobileNetV2 (alpha .5 and input resolution 96): frozen backbone with classifier head, and fine-tuned phase initialized from best frozen checkpoint, last 25 layers excluding BN unlocked; BN remains inference-mode. Original initial weights from official Keras Applications Google storage included and SHA-256 recorded; MobileNetV2 source: https://keras.io/api/applications/mobilenet/mobilenet_models/; Sandler et al. (2018), https://arxiv.org/abs/1801.04381. Keras upstream license applies to code; no additional representation about ImageNet or weights licensing is made. Model has internal normalization, training-only horizontal/vertical flips, rotations and zoom. Loss sparse categorical cross-entropy with inverse training-frequency class weights. Adam. Best checkpoint chosen on validation macro F1.

## Evaluation
See reports/validation_metrics.csv, test_metrics.csv, leaf_group_test_metrics.csv, FINDINGS.md, per-class reports, prediction examples and calibration. Test is a fixed held-out original group split (not an official pre-defined test fold). Selection did not use test results. Group aggregation averages probabilities over multiple photographs of a leaf, not evidence of an independent real-world system. The initial scratch BN validation-only trial was stopped and normalization momentum revised before test evaluation. See log.

## Limitations and risks
- Captured in a controlled benchmark, small resized images, few categories and minority class.
- All categories are supplied labels; classifier has no unknown category, and no evidence for non-potato leaves, other diseases, similar-looking damage, multiple infections, new farm sites or smartphone photographs.
- Grouping by leaf prevents same-leaf leakage but does not confirm plant/farm/session independence.
- Confidence values are model softmax scores, not guaranteed diagnoses. Calibration descriptive, not adjusted or externally validated.
- Grad-CAM coarse attribution (3×3 MobileNet feature map upsampled), not causal or lesion segmentation.
- No validation by plant disease experts in field setting. Avoid treatment decisions based on this model. Consult appropriate plant health specialists for real problems.
- For deployment research use independent farm/plant/date holdouts, expert labeling, uncertainty rejection, error cost review, and monitoring. No production-ready claims.
