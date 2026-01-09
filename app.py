import streamlit as st
import pickle
import re

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

st.title("AI Mental Health Risk Detection")

user_input = st.text_area("Enter your text")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    vec = tfidf.transform([cleaned])
    prediction = model.predict(vec)[0]
    st.success(f"Predicted Category: {prediction}")
