"""TP 05 question creation. Keep the benchmark fixed while reviewing new proposals."""
import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
BENCHMARK_FILE = HERE / "questions.jsonl"
PAGES_PER_CALL = 3
load_dotenv(HERE.parent / ".env")


class Question(BaseModel):
    question: str
    passage: str     # exact passage copied from the paper
    page: int        # page number where the passage is
    answer: str


class QuestionList(BaseModel):
    questions: list[Question]


prompt = '''
You are creating a benchmark to evaluate a RAG system on retail policies.

Read the pages below and generate 2 questions.

Rules:
- Write a complete, self-contained answer supported by the text. Include the policy, relevant conditions and units.
- Copy the passage that contains the answer EXACTLY, word for word (1 to 3 sentences).
- Give the page number of the passage (the number after "=== PAGE").
- The question must mention the company or warranty plan, so it is clear which policy it is about.
- Do not ask about authors, references or figure numbers.

Answer ONLY with JSON in this format:
{{
  "questions": [
    {{
      "question": "...",
      "passage": "exact passage copied from the text",
      "page": 0,
      "answer": "..."
    }}
  ]
}}

Policy: {source}

{pages}
'''

# 2. Normalize text to compare the passage with the PDF text

def normalize(text):
    text = text.lower()
    return re.sub(r"[^a-z0-9]", "", text)   # keep only letters and digits


def generate_questions(pdf_path):
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_groq import ChatGroq

    llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0)
    structured_llm = llm.with_structured_output(QuestionList, method="json_mode")
    all_questions = []
    pages = PyPDFLoader(str(pdf_path)).load()   # same loader as the indexing

    for i in range(0, len(pages), PAGES_PER_CALL):
        window = pages[i:i + PAGES_PER_CALL]

        pages_text = ""
        for page in window:
            pages_text += f"\n=== PAGE {page.metadata['page']} ===\n{page.page_content}\n"

        # One bad LLM answer must not stop the whole run
        try:
            result = structured_llm.invoke(
                prompt.format(source=pdf_path.name, pages=pages_text)
            )
        except Exception as e:
            print("  Skipped pages", i, "to", i + PAGES_PER_CALL - 1, "->", type(e).__name__)
            continue

        for q in result.questions:

            # Check that the passage really exists on that page
            page_text = next(
                (p.page_content for p in window if p.metadata["page"] == q.page),
                ""
            )

            if not normalize(q.passage) or normalize(q.passage) not in normalize(page_text):
                print("  Rejected (passage not found):", q.question)
                continue

            all_questions.append({
                "query_id": f"Q{len(all_questions) + 1:03d}",
                "question": q.question,
                "answer": q.answer,
                "source": pdf_path.name,
                "page": q.page,
                "passage": q.passage,
            })
            print("  Added:", q.question)
    return all_questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, help="Generate candidate questions from a policy PDF")
    args = parser.parse_args()

    if args.pdf:
        items = generate_questions(args.pdf)
        if not items:
            raise SystemExit("No validated questions for this PDF.")
        output = HERE / f"{args.pdf.stem}_candidates.jsonl"
    else:
        items = json.loads((HERE / "curated_questions.json").read_text(encoding="utf-8"))
        output = BENCHMARK_FILE

    with output.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{len(items)} questions saved in {output}")


if __name__ == "__main__":
    main()
