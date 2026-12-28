# Findings — Plant Disease Detection

## Executive summary
**MobileNetV2 fine-tuned** was selected using maximum validation macro F1. On the independent held-out leaf groups, the fixed classifier got **411 of 428 images correct (96.03%)**, macro F1 **0.9162** and healthy recall **100.00%**. Image accuracy is not leaf-level accuracy. The test set comprises 107 leaf groups, each with multiple photographs; these are correlated observations, not 428 independent plants.

## Validation-only selection
| Model | Val accuracy | Val macro F1 | Best epoch within phase | Trainable params |
|---|---:|---:|---:|---:|
| MobileNetV2 fine-tuned | 95.60% | 0.9195 | 4 | 526,019 |
| MobileNetV2 frozen | 95.37% | 0.9162 | 6 | 82,179 |
| Scratch CNN | 88.19% | 0.8374 | 2 | 76,659 |

All model choices and checkpoints were frozen before test evaluation; the fine-tuned phase initialized from the best frozen-phase checkpoint.

## Held-out performance
| Model | Accuracy | Macro F1 | Healthy recall | Disease recall (either blight) |
|---|---:|---:|---:|---:|
| Class prior | 46.73% | 0.2123 | 0.00% | 100.00% |
| Scratch CNN | 89.02% | 0.8601 | 96.43% | 96.50% |
| MobileNetV2 frozen | 95.79% | 0.9309 | 100.00% | 97.75% |
| MobileNetV2 fine-tuned | 96.03% | 0.9162 | 100.00% | 96.50% |

Selected minus scratch CNN macro F1 = +0.0562. The class-prior baseline is a majority/constant class predictor; it cannot identify healthy leaves. Class imbalance makes macro F1 and minority-class recall critical.

## Secondary leaf-group evaluation
After averaging probabilities over all photos of each held-out leaf, the selected checkpoint correctly classified **104/107 groups (97.20%)**, macro F1 **0.9309**. Group-level results are secondary and were not used for checkpoint or model selection. They assume four views of a leaf are available.

## Selected-model class report
| Class | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| Early blight | 1.000 | 0.985 | 0.992 | 200 |
| Healthy | 0.667 | 1.000 | 0.800 | 28 |
| Late blight | 0.984 | 0.930 | 0.956 | 200 |

Directed errors:
- Late blight → Healthy: 14 images
- Early blight → Late blight: 3 images

Test expected calibration error (10 equal-width confidence bins): **1.91%**. Mean softmax confidence: 97.74%. Neither is a guarantee of field diagnostic validity. Test images are from controlled backgrounds and grouped by the source leaf metadata. There is no evidence about unseen farms, seasons or camera conditions; confidence thresholds require independent validation. Grad-CAM is illustrative and coarse, not lesion segmentation or causal reasoning.

## Practical next steps
- Collect independent field photographs with reliable expert/laboratory labels and group by plant, farm, date and capture session.
- Evaluate unknown conditions, other crops, normal aging, abiotic stress, mixed infections and out-of-distribution data independently.
- Consider human agronomy review and calibration on external development data, with uncertainty/rejection policies evaluated before real use.
- Do not use this benchmark as a diagnosis, pesticide recommendation, or treatment decision.

## Scope and provenance
All 2,152 authentic original color potato images from PlantVillage (1000 early blight, 152 healthy, 1000 late blight) were verified byte-for-byte against original Git blob hashes. Leaf groups and exact-pixel hashes were used to split; all 538 source leaf groups are disjoint across train/val/test. Source images and metadata are bundled along with the initial ImageNet weights, all checkpoints, training code, executed notebook, prediction outputs and reports.
