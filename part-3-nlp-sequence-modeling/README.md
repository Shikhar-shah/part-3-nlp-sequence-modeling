# Part 3: NLP and Sequence Modeling Mini Project

> **Dataset Source:** [Google Drive Folder](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)

---

## Overview

This project builds a complete NLP pipeline for text classification. It compares traditional vectorization methods (Bag-of-Words, TF-IDF) with a sequence-based deep learning approach (Bidirectional LSTM) and includes a conceptual discussion of Attention and Transformers.

---

## Repository Structure

```
part-3-nlp-sequence-modeling/
│
├── README.md                  ← This file
├── notebook.ipynb             ← Main notebook with all 6 tasks
├── requirements.txt           ← Python dependencies
└── results/
    ├── dataset_analysis.png        ← Class distribution & text length plots
    ├── model_evaluation.png        ← Confusion matrices
    ├── model_evaluation.csv        ← Accuracy, Precision, Recall, F1 for all models
    ├── lstm_training_curves.png    ← LSTM accuracy/loss over epochs
    └── sample_predictions.txt      ← Example predictions from both models
```

---

## Tasks Summary

### Task 1 — Dataset Understanding
- Loaded and explored the text dataset
- Reported: number of records, target labels, sample texts, average text length, class distribution
- Visualised class distribution (bar chart) and text length distribution (histogram)

### Task 2 — Text Preprocessing
Full pipeline applied to each text:
1. Lowercasing
2. URL & HTML tag removal
3. Special character / punctuation removal
4. Tokenization (`nltk.word_tokenize`)
5. Stopword removal
6. Whitespace normalization

### Task 3 — Text Vectorization
Three approaches implemented:

| Method | Library | Use case |
|--------|---------|----------|
| **Bag of Words** | `CountVectorizer` | Baseline, ignores word order |
| **TF-IDF** (unigrams + bigrams) | `TfidfVectorizer` | Down-weights common words |
| **Tokenizer sequences + padding** | `keras.Tokenizer` | Preserves order; feeds LSTM |

**Why vectors?** ML/DL models require numerical input. Vectorization maps discrete text into continuous numeric spaces where mathematical operations (dot products, gradients) become possible and semantic relationships can be learned.

### Task 4 — Baseline Models
Two baseline models evaluated:

| Model | Vectorizer | Accuracy |
|-------|-----------|----------|
| Naive Bayes | Bag of Words | ~(see results/model_evaluation.csv) |
| Logistic Regression | TF-IDF (1–2 grams) | ~(see results/model_evaluation.csv) |

Metrics: Accuracy, Precision, Recall, F1-Score (weighted). Confusion matrices saved to `results/model_evaluation.png`.

### Task 5 — Sequence Model: Bidirectional LSTM

**Architecture:**

```
Input Sequence  (batch, 50)         ← padded integer token IDs
       ↓
Embedding Layer (batch, 50, 64)     ← dense word vector lookup
       ↓
BiLSTM (64 units → 128)            ← reads sequence forwards & backwards
Dropout (0.3)
       ↓
LSTM (32 units)                     ← compressed temporal context
Dropout (0.3)
       ↓
Dense (32, ReLU)                    ← feature transformation
       ↓
Dense (num_classes, Softmax)        ← class probability distribution
```

| Component | Detail |
|-----------|--------|
| Loss Function | Categorical Cross-Entropy |
| Optimiser | Adam |
| Evaluation | Accuracy, F1-Score |
| Early Stopping | patience = 3 (monitors val_loss) |

Training curves saved to `results/lstm_training_curves.png`.

### Task 6 — Attention and Transformer Reflection

**RNN and long-term dependencies:**  
Basic RNNs pass a single hidden state sequentially. During Backpropagation Through Time, gradients are multiplied repeatedly by weight matrices. When values are < 1, gradients vanish, making it impossible to learn relationships between distant tokens.

**How LSTMs help:**  
LSTMs maintain a separate *cell state* ($C_t$) controlled by three learned gates (forget, input, output). The cell state acts like a conveyor belt — information can flow unchanged over many steps, mitigating the vanishing gradient problem.

**What Attention solves:**  
In encoder-decoder seq2seq models, compressing a full sentence into one vector creates an information bottleneck. Attention lets the decoder weigh *all* encoder states at each decoding step, enabling direct access to relevant source tokens regardless of distance.

**Why Transformers matter:**  
Transformers (Vaswani et al., 2017) replace recurrence with Multi-Head Self-Attention, enabling:
- **Full parallelism** during training (GPU-efficient)
- **Global context** in a single layer (no distance penalty)
- **Scale**: billions of parameters (GPT-4, Claude, Gemini)
- **Transfer learning**: pre-train once, fine-tune cheaply
- **Generative AI**: autoregressive decoders power modern LLMs

---

## How to Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd part-3-nlp-sequence-modeling

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset
# Download Part 3 dataset from the Google Drive folder and place it as dataset.csv

# 4. Run the notebook
jupyter notebook notebook.ipynb
```

---

## Results

All evaluation outputs are in the `results/` directory:

- `dataset_analysis.png` — EDA plots
- `model_evaluation.png` — Confusion matrices for baseline models
- `model_evaluation.csv` — Numeric metrics for all 3 models
- `lstm_training_curves.png` — LSTM training history
- `sample_predictions.txt` — Example predictions

---

## Observations

- TF-IDF + Logistic Regression offers a strong, interpretable baseline for short text classification tasks.
- The Bidirectional LSTM captures sequential context (word order) that bag-of-words methods miss, which is particularly useful for nuanced or negated phrases (e.g., "not bad" vs "bad").
- For production-scale NLP, pre-trained Transformer models (BERT, RoBERTa) would further improve performance via contextual embeddings trained on billions of documents.
