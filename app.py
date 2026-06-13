import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("🤖 FAQ Chatbot")

data = pd.read_csv("faq_data.csv")

user_question = st.text_input("Ask a question:")

if st.button("Get Answer"):
    vectorizer = TfidfVectorizer()

    questions = data["Question"].tolist()

    vectors = vectorizer.fit_transform(
        questions + [user_question]
    )

    similarity = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )

    index = similarity.argmax()

    answer = data.iloc[index]["Answer"]

    st.success(answer)python -m streamlit run app.py