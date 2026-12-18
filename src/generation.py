"""Prompt and generate() from TP 05, 04-benchmarking_generation.ipynb."""
from langchain_groq import ChatGroq

from src.config import GROQ_MODEL_NAME

llm = ChatGroq(model=GROQ_MODEL_NAME, temperature=0, timeout=60, max_retries=3)

prompt = '''Answer the question using only the context below.
If the answer is not in the context, say "I don't know".
Apply policy conditions only to the retailer they describe.
If the retailer is unclear and the passages give conflicting rules, ask which retailer applies.

Context:
{context}

Question: {question}'''


def generate(question, contexts):
    passages = [passage.strip() for passage in contexts if passage.strip()]
    if not passages:
        return "I don't know"

    context = "\n\n".join(passages)
    return llm.invoke(prompt.format(context=context, question=question)).content
