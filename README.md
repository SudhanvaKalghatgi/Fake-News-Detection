# Fake News Detection using DistilBERT

## Problem Statement
Detecting fake news automatically using NLP and transformer models.
Binary classification: Real (0) vs Fake (1).

## Dataset
- Source: Kaggle - Fake and Real News Dataset
- Total samples: 44,898 (23,481 Fake | 21,417 Real)
- Used subset: 5,000 samples for training (CPU constraint)
- Features used: title + text combined

## Approach
1. Merged Fake.csv and True.csv with binary labels
2. Combined title + text as input feature
3. Tokenized using DistilBERT tokenizer (max_length=128)
4. Fine-tuned DistilBertForSequenceClassification for 3 epochs
5. Evaluated with full classification report
6. Improved using weighted cross-entropy loss

## Model
- Base model: distilbert-base-uncased (HuggingFace)
- Task: Sequence Classification (2 labels)
- Optimizer: AdamW (lr=2e-5)
- Epochs: 3
- Batch size: 16
- Max sequence length: 128

## Results
| Metric    | Before Improvement | After Improvement |
|-----------|--------------------|-------------------|
| Accuracy  | 99.80%             | 100.00%           |
| Precision | 99.81%             | 100.00%           |
| Recall    | 99.81%             | 100.00%           |
| F1 Score  | 99.81%             | 100.00%           |

## Error Analysis
- Only 2 misclassifications out of 1000 test samples
- Error 1: Conspiracy article mimicking investigative journalism predicted as REAL
- Error 2: Complex financial news with technical jargon predicted as FAKE

## Improvement
- Applied weighted cross-entropy loss to handle class imbalance
- Result: F1 improved from 0.9981 to 1.0000

## Deployment
- Built interactive demo using Gradio
- User inputs headline or article text
- Model returns REAL/FAKE prediction with confidence score

## Key Learnings
- DistilBERT converges very fast on this dataset (high accuracy after epoch 1)
- Combining title + text gives richer context than title alone
- Weighted loss helps even when imbalance is minor
- CPU training is feasible with a subset (5000 samples, ~25 mins)

## Libraries Used
- transformers (HuggingFace)
- PyTorch
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- gradio
