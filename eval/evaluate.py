import json
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent.parent))
load_dotenv()

from app import llm
from app.rag import Retriever

questions = json.loads((Path(__file__).parent / "questions.json").read_text())
answerable = [q for q in questions if q["source"]]


def has_all(text, values):
    return all(v.lower() in text.lower() for v in values)


def retrieval(mode):
    retriever = Retriever(mode)
    hits, reciprocal = 0, 0
    for q in answerable:
        for rank, chunk in enumerate(retriever.search(q["question"]), 1):
            if chunk["source"] == q["source"] and has_all(chunk["text"], q["must"]):
                hits += 1
                reciprocal += 1 / rank
                break
        else:
            print(f"  missed: {q['question']}")
    total = len(answerable)
    print(f"{mode}: hit@5={hits / total:.2f} mrr={reciprocal / total:.2f}")


def answers():
    retriever = Retriever()
    passed = 0
    for q in questions:
        result = llm.answer(q["question"], retriever.search(q["question"], 8))
        if q["source"]:
            cited = any(s["document"] == q["source"] for s in result["sources"])
            ok = cited and has_all(result["answer"], q["must"])
        else:
            ok = not result["grounded"]
        passed += ok
        print("PASS" if ok else "FAIL", q["question"], "->", result["answer"])
    print(f"{passed}/{len(questions)} passed")


if __name__ == "__main__":
    if "--answers" in sys.argv:
        answers()
    else:
        for mode in ("vector", "bm25", "hybrid"):
            retrieval(mode)
