import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the LSTM model

model=load_model('next_word_lstm.keras')

# Load the tokenizer

with open('tokenizer.pickle', 'rb') as f:
    tokenizer = pickle.load(f)


# Function to predict the next word

def predict_next_word(model, tokenizer, text, max_sequence_length):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list)>=max_sequence_length:
        token_list=token_list[-(max_sequence_length-1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_length-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)
    for word, index in tokenizer.word_index.items():
        if index==predicted_word_index:
            return word
    return None

#  Streamlit app

# ---------- Streamlit UI ----------

st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🔮",
    layout="centered"
)

st.title("🔮 Next Word Prediction with LSTM")
st.caption("Type a phrase and the model will predict the next word.")

st.divider()

input_text = st.text_input(
    "Enter a sequence of words:",
    placeholder="Example: To be or not to be",
    help="Enter at least 2–3 words for better predictions"
)

col1, col2 = st.columns([1, 1])

with col1:
    predict_btn = st.button("Predict Next Word")

with col2:
    clear_btn = st.button("Clear")

if clear_btn:
    st.rerun()

if predict_btn:

    if not input_text.strip():
        st.warning("⚠️ Please enter some text first.")
    else:
        with st.spinner("Predicting next word..."):
            max_sequence_length = model.input_shape[1] + 1
            next_word = predict_next_word(
                model,
                tokenizer,
                input_text,
                max_sequence_length
            )

        st.success("Prediction complete!")

        st.markdown("### ✨ Next word:")
        st.markdown(
            f"<h2 style='color:#4CAF50;'>{next_word}</h2>",
            unsafe_allow_html=True
        )

st.divider()
st.caption("Built with LSTM + Streamlit")
