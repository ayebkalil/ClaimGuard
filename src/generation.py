"""Prompt and generate() from TP 05, 04-benchmarking_generation.ipynb."""
from langchain_groq import ChatGroq

from src.config import GROQ_MODEL_NAME

llm = ChatGroq(model=GROQ_MODEL_NAME, temperature=0, timeout=60, max_retries=3)

prompt = '''Answer the question using only the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}'''


def generate(question, contexts):
    context = "\n\n".join(contexts)
    return llm.invoke(prompt.format(context=context, question=question)).content
