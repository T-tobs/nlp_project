#!/usr/bin/env python3
import argparse
import re
import sys
from groq import Groq

# -------------------------
# Preprocessing utilities
# -------------------------
def preprocess_text(text: str) -> str:
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)
    # Tokenize (simple whitespace split)
    tokens = text.split()
    # Rejoin tokens (optional: you could return tokens instead)
    return " ".join(tokens)

# -------------------------
# LLM call
# -------------------------
def query_groq(prompt: str, api_key: str) -> str:
    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=300,
    )

    return response.choices[0].message["content"]

# -------------------------
# CLI main function
# -------------------------
def main():
    parser = argparse.ArgumentParser(
        description="CLI app that sends processed natural-language questions to Groq LLM."
    )
    parser.add_argument(
        "question",
        help="The natural-language question you want to ask the model.",
        nargs="?",  # allows interactive mode
    )
    parser.add_argument(
        "--api-key",
        help="Your Groq API key (or set GROQ_API_KEY env var).",
    )

    args = parser.parse_args()

    # Ask interactively if no question was provided
    if not args.question:
        print("Enter your question:")
        args.question = input("> ").strip()

    if not args.api_key:
        import os
        args.api_key = os.getenv("GROQ_API_KEY")
        if not args.api_key:
            print("ERROR: No API key. Provide --api-key or set GROQ_API_KEY.")
            sys.exit(1)

    # Preprocess the question
    preprocessed = preprocess_text(args.question)

    # Construct final prompt
    final_prompt = (
        "The user asked a question. Here is the preprocessed version:\n"
        f"{preprocessed}\n\n"
        "Answer the user's question clearly and concisely."
    )

    # Send to Groq
    try:
        answer = query_groq(final_prompt, args.api_key)
    except Exception as e:
        print("Error calling Groq API:", e)
        sys.exit(1)

    # Display result
    print("\n=== ANSWER ===")
    print(answer)

# -------------------------
# Entry point
# -------------------------
if __name__ == "__main__":
    main()
