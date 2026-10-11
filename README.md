# TNM114-Painting-Style-Classification

Painting style classification project using CNNs and transfer learning for TNM114. The aim is to classify National Gallery of Art (NGA) paintings into five styles: **Baroque, Impressionist, Naive, Realist, and Renaissance**.

## Dataset

The data comes from National Gallery of Art Open Data. `build_dataset_openData.ipynb` applies these filters:

- Keep objects whose `classification` is `Painting`.
- Read non-empty `visualbrowserstyle` labels from `Style` terms and remove duplicate object/style records.
- Keep images marked `primary` and `openaccess=1`, with a non-empty `depictstmsobjectid`, then join them to the painting records.
- Keep styles with at least 200 joined image rows. This leaves the five styles above.
- Exclude objects with multiple retained styles before splitting.

There is no filter on medium or panel shape. The primary-image rule uses NGA's image designation.

The notebook makes a stratified 70/15/15 split of unique `objectid` values with seed 42, then assigns image rows by object ID. There is no object overlap between splits.

| Split | Image rows | Unique artworks |
|---|---:|---:|
| Training | 1225 | 1220 |
| Validation | 261 | 261 |
| Test | 264 | 262 |

Rows are image records, so an artwork can appear more than once within a split. The committed splits are `nga_train.csv`, `nga_validation.csv`, and `nga_test.csv`.

To rebuild the splits, the three raw source CSVs must be at:

```text
dataset/opendata-main/data/objects.csv
dataset/opendata-main/data/objects_terms.csv
dataset/opendata-main/data/published_images.csv
```

Raw data and the ResNet image cache at `dataset/image_cache/` are ignored by Git through the `dataset/` rule. The local `.venv/` is also ignored. Raw source files are only needed when rebuilding the dataset.

## Main files

| File | Purpose |
|---|---|
| [build_dataset_openData.ipynb](build_dataset_openData.ipynb) | Filter NGA records and create the three CSV splits. |
| [build_baseline_CNN.ipynb](build_baseline_CNN.ipynb) | Train and evaluate the 64x64 CNN implemented with NumPy and SciPy. |
| [build_augmentation_CNN.ipynb](build_augmentation_CNN.ipynb) | Run the same CNN with training-time rotation, cropping, and brightness changes. |
| [build_transfer_learning_ResNet18.ipynb](build_transfer_learning_ResNet18.ipynb) | Train only the classifier of an ImageNet-pretrained ResNet18. |
| [build_transfer_learning_ResNet18_frozen_bn.ipynb](build_transfer_learning_ResNet18_frozen_bn.ipynb) | Train only the ResNet18 classifier while keeping BatchNorm running statistics fixed. |
| [build_transfer_learning_ResNet18_finetuned.ipynb](build_transfer_learning_ResNet18_finetuned.ipynb) | Fine-tune ResNet18's `layer4` and classifier without augmentation. |
| [build_transfer_learning_ResNet18_ptf_aug.ipynb](build_transfer_learning_ResNet18_ptf_aug.ipynb) | Partial fine-tuning with training augmentation; corrected saved-checkpoint evaluation and history plots. |
| [compare_ResNet18_seeds.ipynb](compare_ResNet18_seeds.ipynb) | Compare the three ResNet18 configurations across training seeds 42, 7, and 123. |
| [outputs/resnet_seed_results.csv](outputs/resnet_seed_results.csv) | Per-run checkpoint paths, epochs, validation results, and directly computed test metrics. |
| [analyse_ResNet18_errors.ipynb](analyse_ResNet18_errors.ipynb) | Evaluate the non-augmented fine-tuned checkpoint and inspect selected errors. |
| [outputs/finetuned_test_predictions.csv](outputs/finetuned_test_predictions.csv) | Per-row predictions, titles, true styles, softmax scores, and correctness. |

## Single-seed results

Current saved single-seed results on the same 264 test rows:

| Experiment | Input size | Correct / total | Test accuracy | Macro F1 |
|---|---|---:|---:|---:|
| CNN baseline | 64x64 | 137/264 | 51.89% | 0.50 |
| CNN with augmentation | 64x64 | 136/264 | 51.52% | 0.50 |
| ResNet18 classifier only | 224x224 | 159/264 | 60.23% | 0.60 |
| ResNet18 classifier only, frozen BN | 224x224 | 166/264 | 62.88% | 0.62 |
| ResNet18 partial fine-tuning | 224x224 | 181/264 | 68.56% | 0.68 |
| ResNet18 augmented partial fine-tuning | 224x224 | 179/264 | 67.80% | 0.68 |

Macro F1 is shown to two decimal places because the baseline CNN only saves a rounded classification report. See the notebooks for additional precision where available.

## Repeated-seed results

The ResNet18 comparison uses training seeds **42, 7, and 123** with the same fixed CSV splits (dataset split seed 42). All three configurations keep BatchNorm running statistics fixed. These averages are separate from the single-seed results above.

Values are **mean ± sample standard deviation**, calculated with `ddof=1`.

| Experiment | Accuracy (%) | Macro F1 |
|---|---:|---:|
| Classifier-only, frozen BN | 62.88 ± 0.38 | 0.6228 ± 0.0033 |
| Partial fine-tuning | 69.70 ± 1.65 | 0.6907 ± 0.0157 |
| Augmented partial fine-tuning | 69.07 ± 1.33 | 0.6843 ± 0.0111 |

Fine-tuning outperformed classifier-only for all three seeds. Augmentation reduced accuracy for two seeds and tied for one. Three seeds provide an initial consistency check; these results do not establish statistical significance.

See [the comparison notebook](compare_ResNet18_seeds.ipynb) and [results CSV](outputs/resnet_seed_results.csv) for individual runs and paired differences. The verified seed-42 checkpoints were reused, and their historical validation values were preserved. The notebook documents the legacy validation-loss recomputation differences.

## Findings

Partial fine-tuning without augmentation has the highest observed test accuracy. In the single-seed table, augmentation reduced accuracy by one correct CNN prediction and two correct ResNet predictions.

The experiments differ in resolution, preprocessing, optimizer, and BatchNorm handling. CNNs train from scratch on pixels scaled to [0, 1], using per-image gradient descent. ResNets use pretrained weights, ImageNet normalization, Adam, and batches of 16. The original classifier-only ResNet updates BatchNorm running statistics during training; the frozen-BatchNorm control and both fine-tuned variants keep those statistics fixed.

See [the error-analysis notebook](analyse_ResNet18_errors.ipynb) for confusion counts, nine reproducibly selected examples, and discussion. Softmax scores are model scores, not calibrated certainty estimates.

## Setup and usage

The local project environment uses Python 3.13 (currently 3.13.16). [requirements.txt](requirements.txt) lists the notebook dependencies without version pins. For a new setup on Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Select `.venv\Scripts\python.exe` as the notebook kernel in your editor. Use the existing environment if it is already set up.

- **Inspect saved results:** open the notebooks and read their outputs without executing cells.
- **Prepare data:** use the committed splits for the existing experiments. Running `build_dataset_openData.ipynb` regenerates and saves them from the raw CSVs.
- **Evaluate saved models:** run `analyse_ResNet18_errors.ipynb` for the non-augmented fine-tuned model. It loads the checkpoint strictly, evaluates without training, and writes the prediction CSV. The augmented fine-tuning notebook also has a saved-checkpoint loading cell. Other test cells require the matching model weights to be loaded first; CNN weights must be restored from their `.npz` arrays.
- **Run training:** execute the chosen experiment notebook in order. Training uses the training and validation splits, selects the best validation-loss model, and then evaluates on the test split. Running all experiment cells includes training and model saving.

CNN notebooks save `cnn_art_style_model.npz` or `cnn_art_style_model_augmented.npz`. ResNet training saves checkpoints and history CSVs under `outputs/`. These cells can overwrite the corresponding existing model and history files. ResNet notebooks reuse cached images and download missing images; CNN notebooks download images directly.

The seed-comparison notebook verifies and reuses completed runs. New seed runs save distinct checkpoints and histories under `outputs/seed_experiments/`, updating the results CSV after each completed run.

## Incomplete experiment

[build_baseline_CNN-224.ipynb](build_baseline_CNN-224.ipynb) is an unfinished exploratory experiment. It contains evaluation errors and inconsistent saved outputs, so its evaluation results are unreliable and excluded from the table above.
