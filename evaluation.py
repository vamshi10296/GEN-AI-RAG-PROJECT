"""Evaluate retrieval against labeled evidence and answers against the golden set."""
import csv
import json
import re
import tempfile
from pathlib import Path

from generation import generate, verdict
from indexing import step

MODES = ("dense", "hybrid")


def atomic_csv(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding="utf-8",
                                     delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def canonical(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def score_case(case, result, answer, chat):
    target_refusal = case["should_refuse"].lower() == "true"
    hit_rank = None
    correct_page = ""
    if target_refusal:
        correct = answer.refused
    else:
        page = int(case["reference_page"])
        anchor = canonical(case["evidence_anchor"])
        hit_rank = next((r for r, item in enumerate(result.passages, 1)
                         if item.page == page and anchor in canonical(item.text)), 0)
        correct_page = int(any(p.page == page for p in answer.sources))
        patterns = json.loads(case["required_patterns"])
        correct = not answer.refused and all(re.search(p, answer.text, re.I) for p in patterns)
    faithful = ""
    if not answer.refused:
        faithful = int(verdict(chat, "Does the cited text entail EVERY factual claim in the response? "
                               "Allow paraphrases. A changed time, entity, quantity, or unsupported "
                               "extra condition is a failure. Judge factual support only.",
                               {"response": answer.text, "cited_text": [x.text for x in answer.sources]}))
    return {"retrieved_ids": " ".join(x.id for x in result.passages),
            "retrieved_pages": " ".join(str(x.page) for x in result.passages),
            "first_relevant_rank": "" if hit_rank is None else hit_rank,
            "hit_at_3": "" if hit_rank is None else int(hit_rank > 0),
            "reciprocal_rank_at_3": "" if hit_rank is None else (1 / hit_rank if hit_rank else 0),
            "generated_answer": answer.display(), "cited_chunks": " ".join(x.id for x in answer.sources),
            "correct_cited_page": correct_page, "refused": int(answer.refused),
            "answer_correct": int(correct), "faithful": faithful,
            "retrieved_context": json.dumps([{"id": x.id, "page": x.page, "text": x.text}
                                            for x in result.passages], ensure_ascii=False)}


def mean(rows, key):
    vals = [row[key] for row in rows if row[key] != ""]
    return sum(vals)/len(vals) if vals else ""


def evaluate(retriever, chat, golden, out):
    step(8, "EVALUATE BOTH PIPELINES (K = 3)")
    with golden.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f))
    if not cases:
        raise ValueError("The golden test set is empty.")
    print(f"Golden set: {golden.name} | questions: {len(cases)}")
    print("A = dense top 3; B = BM25 + dense + RRF top 3. Both use the same local LLM.")
    print("ID  | Pipeline | First relevant rank | Correct | Faithful | Refused")
    rows, metrics = [], []
    for mode in MODES:
        run = []
        for case in cases:
            ranking = retriever.search(case["question"], mode)
            answer = generate(chat, case["question"], ranking.passages)
            scores = score_case(case, ranking, answer, chat)
            row = {"pipeline": mode, **case, **scores}
            run.append(row)
            print(f"{case['id']:<3} | {mode:<8} | {str(row['first_relevant_rank']):>19} |"
                  f" {row['answer_correct']:>7} | {str(row['faithful']):>8} | {row['refused']:>7}", flush=True)
        rows.extend(run)
        expected = [r for r in run if r["should_refuse"].lower() == "true"]
        answerable = [r for r in run if r["should_refuse"].lower() == "false"]
        metrics.append({"pipeline": mode, "questions": len(run), "answerable": len(answerable),
                        "unanswerable": len(expected), "answers_given": sum(1-r["refused"] for r in run),
                        "hit_at_3": mean(run, "hit_at_3"), "mrr_at_3": mean(run, "reciprocal_rank_at_3"),
                        "answer_correctness": mean(run, "answer_correct"), "faithfulness": mean(run, "faithful"),
                        "refusal_rate": mean(run, "refused"), "correct_refusal_rate": mean(expected, "refused"),
                        "false_refusal_rate": mean(answerable, "refused")})
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "results.csv", rows)
    atomic_csv(out / "metrics.csv", metrics)
    print("\nMetric                         | Dense baseline | Hybrid RAG")
    for name, label in [("hit_at_3", "Hit Rate @ 3"), ("mrr_at_3", "MRR @ 3"),
                         ("answer_correctness", "Answer Correctness"), ("faithfulness", "Faithfulness"),
                         ("refusal_rate", "Refusal Rate (all questions)"),
                         ("correct_refusal_rate", "Correct refusal (unanswerable)"),
                         ("false_refusal_rate", "False refusal (answerable)")]:
        vals = [f"{m[name]:.4f}" if m[name] != "" else "n/a" for m in metrics]
        print(f"{label:<30} | {vals[0]:>14} | {vals[1]:>10}")
    print("Saved results.csv (per question) and metrics.csv (per pipeline).")
    return metrics
