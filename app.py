import streamlit as st
import re
from groq import Groq

# -------------------------
# Preprocessing utilities
# -------------------------
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)  # remove punctuation
    tokens = text.split()
    return " ".join(tokens)

# -------------------------
# LLM call
# -------------------------
def query_groq(prompt: str, api_key: str = st.secrets["GROQ_API_KEY"]) -> str:
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=600,
    )
    return response.choices[0].message.content


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Groq LLM Web App", layout="centered")

st.title("💬 Groq LLM Web Interface")
st.write("Ask a question, view preprocessing, and see the model’s answer.")


# Input question
user_question = st.text_area(
    "Enter your question:",
    height=120,
    placeholder="Type your question here..."
)

if st.button("Submit Question"):
    if not user_question.strip():
        st.error("Please enter a question.")
    else:
        # Preprocess
        processed = preprocess_text(user_question)

        st.subheader("Processed Question")
        st.code(processed)

        # Construct final prompt
        final_prompt = (
            "The user asked a question. Here is the preprocessed version:\n"
            f"{processed}\n\n"
            "Answer the user's question clearly and concisely."
        )

        # Call Groq
        with st.spinner("Querying Groq LLM..."):
            try:
                answer = query_groq(final_prompt)
            except Exception as e:
                st.error(f"Error contacting Groq API: {e}")
                st.stop()

        # Show answer
        st.subheader("LLM Answer")
        st.write(answer)
