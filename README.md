# sentiment-analyser

Three-class sentiment classifier (negative, neutral, positive) for short Twitter-style text, written in PyTorch without pretrained embeddings.

## Model

Embedding -> 2-layer bidirectional LSTM -> additive self-attention -> linear classifier.

## Notebook contents

1. Synthetic dataset generation, so the notebook runs without downloads. The dataset cell can be replaced with a real labelled CSV.
2. Text cleaning (URLs, mentions, hashtags, repeated punctuation) and a hand-built vocabulary.
3. Training with AdamW and a cosine learning-rate schedule, keeping the best checkpoint.
4. Test-set evaluation and per-word attention weights for individual predictions.

## Running

Open `sentiment_analyser.ipynb` in Jupyter with `torch`, `pandas`, `numpy`, `scikit-learn`, `matplotlib` and `seaborn` installed.

Results on the synthetic data are not representative of real-world performance.
