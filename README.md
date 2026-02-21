# 🔮 Next Word Prediction using LSTM & GRU

A deep learning based language modeling project that predicts the next word in a given sequence using Recurrent Neural Networks (LSTM and GRU).

Built using TensorFlow/Keras and deployed with Streamlit.

---

## 📌 Project Overview

This project implements a Neural Language Model trained on Shakespeare’s *Hamlet* corpus to perform next-word prediction.

The model learns contextual word representations and sequence dependencies using:

- Embedding Layers
- Multi-layer LSTM / GRU Networks
- Softmax-based probabilistic output layer

---

## 🧠 Problem Statement

Given a sequence of words:

```
"To be or not to be"
```

Predict the most probable next word using a trained RNN model.

Mathematically:

P(w_t | w_1, w_2, ..., w_{t-1})

---

## 📂 Project Structure

```
📁 6 - LSTM & GRU Project
├── app.py
├── experiments.ipynb
├── hamlet.txt
├── next_word_lstm.keras
└── tokenizer.pickle
```

---

## ⚙️ Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- NLTK (Gutenberg Corpus)
- Scikit-learn
- Streamlit

---

## 🔄 Project Pipeline

### 1️⃣ Data Collection
- Shakespeare’s *Hamlet* from NLTK Gutenberg corpus.

### 2️⃣ Text Preprocessing
- Lowercasing
- Tokenization
- Vocabulary indexing
- N-gram sequence generation
- Sequence padding (pre-padding)

### 3️⃣ Model Architecture

Embedding Layer → GRU/LSTM → Dropout → GRU/LSTM → Dense Softmax

Example architecture:

```
Embedding(total_words, 100)
GRU(150, return_sequences=True)
Dropout(0.2)
GRU(100)
Dense(total_words, activation="softmax")
```

### 4️⃣ Training
- Loss: Categorical Crossentropy
- Optimizer: Adam
- Train/Test split: 80/20
- Epochs: 50

### 5️⃣ Deployment
- Model saved using Keras
- Tokenizer serialized using Pickle
- Streamlit app for real-time prediction

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository

```
git clone https://github.com/your-username/next-word-prediction-lstm.git
cd next-word-prediction-lstm
```

### 2️⃣ Create Virtual Environment

```
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
```

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit App

```
streamlit run app.py
```

---

## 📊 Model Objective

The model predicts the next word by learning:

- Sequential word dependencies
- Context-aware embeddings
- Long-term dependencies via gated RNN units

---

## 🔬 Concepts Demonstrated

- Recurrent Neural Networks (RNNs)
- LSTM and GRU gating mechanisms
- Word Embeddings
- N-gram Language Modeling
- Sequence Padding
- Multi-class Softmax Classification
- Model Serialization
- ML Deployment with Streamlit

---

## 📈 Future Improvements

- Add Perplexity metric
- Implement temperature-based sampling
- Add Beam Search decoding
- Compare LSTM vs GRU performance
- Introduce Attention mechanism
- Extend to multi-word generation

---

## 👨‍💻 Author

Shardul Rana

---

## 📜 License

MIT License