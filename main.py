"""Command-line entry points for a full run and an instructor's live questions."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import tempfile
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from sentence_transformers import SentenceTransformer
import pytesseract
from evaluation import evaluate
from generation import MODEL_FILE, generate, local_llm
from indexing import MODEL_ID, MODEL_REV, build, open_index, step
from retrieval import POOL, RRF_K, Retriever, print_ranking

ROOT = Path(__file__).resolve().parent
DEMOS = [
    "My train gets in late on Saturday. What time does the hostel gate close?",
    "I misplaced my room key. Who should I report it to?",
    "How much does a replacement room key cost in rupees?",
]


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def run_info(args):
    packages = ["PyMuPDF", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
    step(0, "RUN INFO")
    print(f"Student / team : {args.student}\nDocument       : {args.pdf.name}")
    print(f"Python version : {platform.python_version()}")
    print("Libraries      :", ", ".join(f"{p}=={version(p)}" for p in packages))
    print(f"OCR engine     : Tesseract {pytesseract.get_tesseract_version()}")
    print(f"LLM used       : {args.model.name} (local llama.cpp, temperature 0)")
    print("Run started    :", datetime.now().astimezone().isoformat(timespec="seconds"))


def demo(retriever, chat, questions):
    step(6, "RETRIEVE: HYBRID SEARCH RAG")
    print(f"BM25 and dense candidate depth = {POOL}; reciprocal rank fusion k = {RRF_K}; final K = 3")
    rankings = []
    for n, question in enumerate(questions, 1):
        print(f"\nQ{n}. {question}")
        result = retriever.search(question, "hybrid")
        print_ranking(result)
        rankings.append(result)
    step(7, "GENERATE ANSWERS FROM RETRIEVED CONTEXT (LLM)")
    for n, (question, ranking) in enumerate(zip(questions, rankings), 1):
        answer = generate(chat, question, ranking.passages)
        print(f"\nQ{n}. {question}\nAnswer: {answer.display()}")
        print("Evidence:", ", ".join(x.id for x in answer.sources) or "none; refused")


def execute(args):
    run_info(args)
    encoder = SentenceTransformer(MODEL_ID, revision=MODEL_REV, device="cpu",
                                  local_files_only=args.offline)
    if args.command in ("run", "index"):
        collection = build(args.pdf, args.work_dir, encoder)
        if args.command == "index":
            return
    else:
        collection = open_index(args.pdf, args.work_dir)
    retriever = Retriever(collection, encoder)
    with local_llm(args.model) as chat:
        if args.command == "run":
            demo(retriever, chat, DEMOS)
            evaluate(retriever, chat, args.golden, args.out)
        elif args.command == "ask":
            demo(retriever, chat, [args.question])
        else:
            print("Ask the instructor's question. Enter /quit to finish.")
            while True:
                try:
                    question = input("Question> ").strip()
                except EOFError:
                    break
                if question.lower() == "/quit":
                    break
                if question:
                    demo(retriever, chat, [question])
    print("\nRun finished   :", datetime.now().astimezone().isoformat(timespec="seconds"))
    if args.command == "run":
        print("========== RUN COMPLETE ==========")


def write_form_fields(transcript):
    raw = transcript.read_bytes()
    starts = [0] + [re.search(fr"^========== STEP {i}:".encode(), raw, re.M).start()
                    for i in (3, 6, 8)] + [len(raw)]
    names = ("01_steps_0_to_2.txt", "02_steps_3_to_5.txt", "03_steps_6_to_7.txt",
             "04_step_8_and_run_complete.txt")
    dest = transcript.parent / "form_outputs"
    dest.mkdir(exist_ok=True)
    for name, begin, end in zip(names, starts, starts[1:]):
        (dest / name).write_bytes(raw[begin:end])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "index", "ask", "chat"])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--pdf", type=Path, default=ROOT/"data"/"hostel_handbook_scanned.pdf")
    parser.add_argument("--golden", type=Path, default=ROOT/"golden_test_set.csv")
    parser.add_argument("--model", type=Path, default=ROOT/".models"/MODEL_FILE)
    parser.add_argument("--work-dir", type=Path, default=ROOT/".work")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--student", default=os.environ.get("RAG_STUDENT", "Not provided"))
    parser.add_argument("--offline", action="store_true", help="Require a cached SBERT model.")
    args = parser.parse_args()
    if args.command == "ask" and not (args.question or "").strip():
        parser.error("ask requires a quoted question")
    if args.command == "run":
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out, prefix="run-", suffix=".log",
                                         encoding="utf-8", delete=False) as logfile:
            with redirect_stdout(Tee(sys.stdout, logfile)):
                execute(args)
        transcript = args.out / "terminal_output.txt"
        Path(logfile.name).replace(transcript)
        write_form_fields(transcript)
    else:
        execute(args)


if __name__ == "__main__":
    main()
