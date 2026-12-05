# Quishing Detection: Random Forest vs. Vision Transformer

## Project Overview

This project uses machine learning to detect phishing QR codes (quishing) and distinguish them from benign QR codes.

The project compares two models:
- Random Forest
- Vision Transformer (ViT)

The goal is to evaluate how effectively each model identifies phishing QR codes.

## Dataset

The dataset is from Trad and Chehab (2025).

Dataset: [Detecting Quishing Attacks with Machine Learning Techniques Through QR Code Analysis](https://github.com/fouadtrad/Detecting-Quishing-Attacks-with-Machine-Learning-Techniques-Through-QR-Code-Analysis)

- Total QR codes: 9,987
- Benign QR codes (label 0): 5,005
- Phishing QR codes (label 1): 4,982
- Image dimensions: 69 × 69 grayscale pixels
- Features: 4,761 pixel values per QR code
- Missing values: None

## Data Splitting

The dataset was divided using a stratified 70/15/15 split with random seed 42.

| Split | Rows |
|---|---:|
| Training | 6,990 |
| Validation | 1,498 |
| Testing | 1,499 |
| Total | 9,987 |

No exact duplicate samples from the training set were found in the validation or test sets.

## Models

### Random Forest

The Random Forest model used:
- 100 trees
- Random seed: 42
- Flattened 4,761-pixel input features
- Classification threshold: 0.4000

### Vision Transformer (ViT)

The Vision Transformer used the pretrained `google/vit-base-patch16-224-in21k` model.

Configuration:
- Images resized from 69 × 69 to 224 × 224
- Converted to RGB
- Training epochs: 3
- Batch size: 8
- Learning rate: 2e-5
- Random seed: 42
- Classification threshold: 0.296501

## Results

Both models were evaluated on the same test set of 1,499 QR codes.

| Metric | Random Forest | Vision Transformer |
|---|---:|---:|
| AUROC | 0.8946 | 0.8884 |
| Average Precision | 0.9009 | 0.9013 |
| Precision | 0.7455 | 0.7653 |
| Recall | 0.8810 | 0.8503 |
| False Positive Rate | 0.2996 | 0.2597 |
| Threshold | 0.4000 | 0.296501 |

### Results Interpretation

- Random Forest achieved a slightly higher AUROC and recall.
- Vision Transformer achieved higher precision and a lower false positive rate.
- The AUROC difference was -0.0062 (ViT minus Random Forest).

The difference did not exceed the prespecified decision threshold of ±0.0163. Therefore, the comparison is **inconclusive under the prespecified decision rule**.

## Error Analysis

The error analysis examined 10 false positives and 10 false negatives from the Random Forest model.

| Error Category | False Positives | False Negatives | Total |
|---|---:|---:|---:|
| Higher visual density | 7 | 7 | 14 |
| Lower visual density | 3 | 3 | 6 |
| Total | 10 | 10 | 20 |

The sampled errors occurred more frequently in the higher visual-density category. This observation does not establish that visual density caused the classification errors.

## Project Files

- `README.md` — Project overview, methodology, and results
- `random_forest.py` — Random Forest implementation
- `split.csv` — Training, validation, and test split assignments
- `scores.csv` — Model evaluation results
- `errors.csv` — False positive and false negative samples
- `check_checkpoint.py` — Checkpoint validation script

## References

1. Trad and Chehab (2025). *Detecting Quishing Attacks with Machine Learning Techniques Through QR Code Analysis.*
2. [Scikit-learn Documentation](https://scikit-learn.org/stable/supervised_learning.html)
3. [Hugging Face Image Classification Documentation](https://huggingface.co/docs/transformers/tasks/image_classification)

## Reproducibility

The experiment used random seed 42 for the data split and model configuration. Both models were evaluated using the same held-out test set.

The evaluation checkpoint includes the split, scores, and error analysis files.
