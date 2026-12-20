# Arabic Medical Text Classification

An Arabic natural language processing project for classifying medical questions into medical specialty categories using transformer-based models, traditional machine learning, cross-validation, and ensemble learning.

## Overview

This project explores different approaches to Arabic medical text classification, combining pretrained Arabic language models with traditional NLP techniques to improve classification performance.

The main pipeline uses five-fold cross-validation to generate out-of-fold predictions, followed by a stacking ensemble that learns how to combine predictions from different models.

The project was developed as part of an Arabic text classification competition.

## Competition

This project was developed for the **Arabic Medical Question Classification – FITE NLP 2026** competition.

- **Platform:** Kaggle
- **Competition:** [Arabic Medical Question Classification – FITE NLP 2026](https://www.kaggle.com/competitions/arabic-medical-question-classification-fite-nlp-2026)
- **Leaderboard:** [View Competition Leaderboard](https://www.kaggle.com/competitions/arabic-medical-question-classification-fite-nlp-2026/leaderboard)

## Methodology

The classification pipeline consists of several stages:

### 1. Data preprocessing

- Combined training and validation datasets.
- Removed empty questions and duplicate entries.
- Identified and removed questions with conflicting labels.
- Normalized Arabic text using Unicode normalization.
- Removed Arabic diacritics and tatweel.
- Converted Arabic-Indic digits into standard digits.
- Grouped normalized duplicate questions to prevent data leakage between cross-validation folds.

### 2. Traditional machine learning

Implemented a TF-IDF-based classification pipeline using:

- Word-level TF-IDF features (unigrams and bigrams).
- Character-level TF-IDF features.
- Linear Support Vector Classification (LinearSVC).
- Cosine similarity-based k-nearest-neighbor features.

These features provide additional information to the ensemble, particularly for identifying similar or near-duplicate questions.

### 3. Transformer-based classification

Implemented fine-tuning pipelines for multiple pretrained Arabic language models:

| Model | Architecture |
|---|---|
| AraBERT v0.2 Twitter | BERT |
| MARBERT v2 | BERT |
| CAMeLBERT-mix | BERT |
| AraBERT v0.2 Large | BERT Large |
| ARBERT v2 | BERT |

The training pipeline includes:

- Five-fold cross-validation.
- Class-weighted cross-entropy loss.
- Label smoothing.
- Layer-wise learning-rate decay.
- AdamW optimization.
- Linear learning-rate scheduling.
- Mixed-precision training.
- Length-bucketed batching to reduce padding.
- Resumable training with individual fold predictions saved to disk.

### 4. Ensemble learning and stacking

Instead of relying on a single model, predictions from the different models are combined using a stacking approach.

The ensemble:

1. Collects out-of-fold predictions from completed transformer models.
2. Combines model probabilities with TF-IDF/SVM and kNN features.
3. Trains a Logistic Regression meta-classifier.
4. Evaluates different regularization strengths using cross-validation.
5. Generates final predictions using the trained stacker.

An additional class-bias optimization experiment evaluates whether adjusting class-specific prediction biases improves macro-F1.

### 5. Experimental extensions

The notebook also includes optional experiments:

- **QLoRA / LoRA:** Parameter-efficient fine-tuning of a quantized Qwen2.5 sequence-classification model.
- **Pseudo-labelling:** Using high-confidence predictions on unlabeled test examples as additional training data.
- **Label-noise analysis:** Investigating potentially mislabeled training examples.

These extensions are optional and separate from the main ensemble pipeline.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Pandas
- PEFT
- BitsAndBytes
- Google Colab
- Google Drive

## Project Structure

```text
arabic-medical-text-classification/
│
├── Arabic Medical Text Classification.ipynb
├── arabic_bert_v3_llm_lora_noise_clean_(1).py
├── README.md
└── .gitignore
```

Training datasets, generated predictions, checkpoints, and other large experiment artifacts are intentionally excluded from the repository.

## Running the Project

The notebook was designed primarily for Google Colab.

1. Open the notebook in Google Colab.
2. Upload or mount the required dataset files.
3. Configure the Google Drive training directory.
4. Run the preprocessing and cross-validation setup.
5. Train the desired transformer models.
6. Run the stacking section after the required model folds have completed.
7. Evaluate the results and generate the submission files.

### Required dataset files

The pipeline expects:

- `train.csv`
- `validation.csv`
- `test.csv`
- `label_mapping.csv`
- `sample_submission.csv`

These files are not included in this repository.

## Key Features

- Arabic-specific text normalization.
- Multiple pretrained Arabic transformer architectures.
- Traditional NLP and deep learning approaches.
- Grouped five-fold cross-validation.
- Out-of-fold prediction generation.
- Stacking ensemble with Logistic Regression.
- Similarity-based features for near-duplicate detection.
- Resumable training and experiment management.
- Optional parameter-efficient LLM fine-tuning.

## Author

**Hala Almohammad**

GitHub: [@blueishhhh](https://github.com/blueishhhh)