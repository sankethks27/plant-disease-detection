# PlantVillage — original potato color images

## Dataset and attribution
This complete scoped subset contains all 2,152 original color potato leaf photographs from PlantVillage:
- Early blight: 1,000 images
- Healthy: 152 images
- Late blight: 1,000 images

Primary source: https://github.com/spMohanty/PlantVillage-Dataset/tree/master/raw/color
Dataset card and license: https://huggingface.co/datasets/mohanty/PlantVillage (Creative Commons Attribution-ShareAlike 3.0 Unported, https://creativecommons.org/licenses/by-sa/3.0/).
Attribution: Sharada P. Mohanty, David P. Hughes and Marcel Salathé (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science, doi:10.3389/fpls.2016.01419; Hughes & Salathé (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, https://arxiv.org/abs/1511.08060. Full dataset contains many more crops/diseases; these are all potato classes only, not the full multicrop collection.

## Integrity and acquisition
The blight files were retrieved from https://github.com/ai-agriculture-circuits-and-systems/Plant_Village_Potato (republisher's own CC BY 4.0 declaration; notices retained). A streamed archive download was incomplete but contained all 2,000 original blight color members. Each was extracted with CRC and exact size verified, then independently validated against its original upstream Git blob SHA-1. All 152 healthy source files were downloaded directly from the original spMohanty repository and verified against upstream Git blob SHA-1. This subset contains the exact *original byte content*, not synthetic, augmented, segmented, grayscale or duplicate filename copies. The entire derivative archive is intentionally not bundled; it contained extraneous and duplicated variants. The subset was re-packaged without recompressing the original JPEG content and source-documentation files record each path, SHA-256, Git blob SHA-1 and upstream URL. Upstream API records are included. The more restrictive upstream CC BY-SA 3.0 terms apply to the images and adapted dataset. Source image derivatives preserve this attribution and license.

Leaf group metadata: https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf_grouping/leaf-map.json. A full upstream leaf map is included; only the potato keys are used. Stem after triple underscore (lowercase) maps into leaf-map.json. All 2,152 original keys are accounted for.

## File inventory
- original/PlantVillage_Potato_Original_Color.zip: 2,152 original JPEGs (three named folders); source documentation and API manifest records.
- original/leaf-map.json: original published leaf grouping metadata.
- original/UPSTREAM_DATASET_CARD.md: upstream dataset card.
- processed/potato_leaf_splits.npz: train/val/test arrays x_train, y_train, x_val, y_val, x_test, y_test, and train_ids, val_ids, test_ids. Images stored as uint8 RGB 96×96×3 after Pillow Lanczos resizing and EXIF transpose. All 2,152 photographs are retained.
- processed/image_manifest.csv.gz: one row per source image; row ID, original filenames/classes, source URL, retrieval path, Git blob SHA-1, SHA-256, source leaf group, group used for splitting, exact pixel checksums at original and resized resolution, dimensions, RGB channel averages, split and label. Color summaries are for EDA only.
- processed/class_counts.csv and data_audit.json: image and leaf group counts, overlap checks, seeds, data hashes.

## Labels
0 = Early blight, 1 = Healthy, 2 = Late blight. These are the supplied categorical labels, not medically/biologically confirmed diagnoses by this project.

## Method
538 distinct source leaf groups, four photographs each. Unite any exact raw/resized image duplicates and related source IDs using union-find (no cross-split duplicates observed). Seeded StratifiedGroupKFold 5-fold split chooses one held-out test fold; split remaining groups with 4-fold stratified group splitting to choose validation. 323/108/107 distinct train/validation/test groups and 1,292/432/428 images. The training class weights address imbalance using N/(3 × class count). Augmentation only during training. No source variants are shared across splits. Test class support: 200 early blight, 28 healthy, 200 late blight. Small minority test class and correlated images require caution. Source grouping does not verify independence of farms, plants or dates.
