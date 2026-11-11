"""Compare chunking strategies on the NSBM evaluation dataset (Group 2).

HOW TO USE
    1. Edit the SETTINGS block below (turn strategies on/off with True/False).
    2. From the Lab-05-RAG-Pipeline folder, with rag_env active and Ollama running:
           python group-activity/src/evaluate.py

OUTPUT (in group-activity/results/)
    <strategy>.csv   one row per question: retrieved pages, answer, scores, timings,
                     and a "manual_correct" column for checking answers by hand
                     (marks already entered are kept when a run is repeated
                     and the answer has not changed)
    summary.csv      one row per strategy run - the main comparison table
    by_type.csv      accuracy per question type for every strategy run
"""
# =====================================================================
# SETTINGS - edit here
# =====================================================================
RUN_FIXED = True           # 1. fixed-size chunking (baseline)
RUN_SECTION = True         # 2. section-based chunking
RUN_PARENT_CHILD = True    # 3. parent-child retrieval

RETRIEVAL_ONLY = False     # True = skip the LLM: only retrieval metrics (fast, ~1 min)
REBUILD_INDEX = False      # True = re-chunk and re-embed (after adding/changing PDFs)
CLEAN_TEXT = True          # remove repeated page headers + TOC dot leaders (applied to ALL)

# Fixed-size and section-based
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 250        # characters shared between neighbouring chunks
TOP_K = 4                  # chunks given to the LLM

# Parent-child
CHILD_SIZE = 400           # small chunks that are embedded and searched
CHILD_OVERLAP = 50
PARENT_MAX = 4000          # longest parent section given to the LLM (longer ones are split)
CHILD_K = 10               # children retrieved by vector search
PARENT_K = 3               # unique parent sections given to the LLM

NUM_CTX = 8192             # LLM context window (tokens) - big enough for parent sections
QUESTIONS_FILE = "questions.json"
# =====================================================================

import csv            # noqa: E402
import json           # noqa: E402
import re             # noqa: E402
import sys            # noqa: E402
import time           # noqa: E402
from collections import defaultdict   # noqa: E402
from datetime import datetime         # noqa: E402
from pathlib import Path              # noqa: E402
from statistics import mean           # noqa: E402

# Folder layout: Lab-05-RAG-Pipeline/src holds the app (config.py, rag_pipeline.py),
# Lab-05-RAG-Pipeline/group-activity/src holds this file and strategies.py.
SRC_DIR = Path(__file__).resolve().parent
GROUP_DIR = SRC_DIR.parent
LAB_ROOT = GROUP_DIR.parent
sys.path.insert(0, str(LAB_ROOT / "src"))
sys.path.insert(0, str(SRC_DIR))

from langchain_ollama import ChatOllama                              # noqa: E402

import config                                                        # noqa: E402
from rag_pipeline import PROMPT                                      # noqa: E402  (same prompt as the app)
from strategies import FixedSize, SectionBased, ParentChild, format_pages  # noqa: E402

RESULTS_DIR = GROUP_DIR / "results"
DATASET_DIR = GROUP_DIR / "evaluation-dataset"
ABSTAIN_PHRASES = ["couldn't find", "could not find", "not in the provided documents",
                   "not mentioned in the", "does not mention", "no information"]

ROW_FIELDS = ["id", "type", "question", "answerable", "hit", "reciprocal_rank", "retrieved_pages",
              "gold_pages", "correct", "key_fact_score", "abstained", "manual_correct",
              "context_chars", "retrieval_s", "generation_s", "answer", "reference_answer"]
SUMMARY_FIELDS = ["run", "strategy", "date", "chunks_embedded", "avg_chunk_chars", "questions",
                  "hit_rate", "mrr", "answer_accuracy", "key_fact_score", "abstention_accuracy",
                  "false_abstention_rate", "overall_accuracy", "avg_context_chars",
                  "avg_retrieval_ms", "avg_generation_s", "settings"]


# ---------- scoring helpers ----------
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'"))


def _compact(text: str) -> str:
    """Also ignore spaces and hyphens: '011 544 6000' = '0115446000', 'CN 401' = 'cn401'."""
    return re.sub(r"[\s\-]", "", _norm(text))


def fact_found(answer: str, alternatives: list[str]) -> bool:
    """True if ANY accepted wording of a key fact appears in the answer."""
    a, c = _norm(answer), _compact(answer)
    return any(_norm(alt) in a or _compact(alt) in c for alt in alternatives)


def abstained(answer: str) -> bool:
    a = _norm(answer)
    return any(p in a for p in ABSTAIN_PHRASES)


def is_relevant(result: dict, q: dict) -> bool:
    """A retrieved chunk counts if it is from the right document AND covers a gold page."""
    return result["filename"] == q["document"] and bool(result["pages"] & set(q["gold_pages"]))


def avg(values):
    values = list(values)
    return round(mean(values), 3) if values else ""


def generate(llm, question: str, results: list[dict]) -> tuple[str, int]:
    """Same prompt as the app: numbered sources, then the question."""
    parts = [f"[Source {n}] {r['filename']}, {format_pages(r['pages'])}\n{r['text']}"
             for n, r in enumerate(results, start=1)]
    context = "\n\n---\n\n".join(parts)
    response = llm.invoke(PROMPT.invoke({"context": context, "question": question}))
    return response.content.strip(), len(context)


# ---------- one strategy ----------
def evaluate(strategy, name: str, questions: list[dict], llm, settings: str):
    run = strategy.label + ("_retrieval" if RETRIEVAL_ONLY else "")
    print(f"\n{'=' * 70}\n{name}  ->  {run}\n{'=' * 70}")

    t = time.time()
    stats = strategy.build(rebuild=REBUILD_INDEX)
    action = "Chunked + embedded" if stats["embedded"] else "Loaded existing index"
    print(f"{action}: {stats['chunks']} chunks, avg {stats['avg_chars']:.0f} chars "
          f"({time.time() - t:.1f}s)")
    if "parents" in stats:
        print(f"Parents: {stats['parents']} sections, avg {stats['avg_parent_chars']:.0f} chars")

    rows = []
    for i, q in enumerate(questions, start=1):
        t0 = time.time()
        results = strategy.retrieve(q["question"])
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"],
            "answerable": q["answerable"],
            "retrieved_pages": "; ".join(format_pages(r["pages"]) for r in results),
            "gold_pages": ", ".join(map(str, q["gold_pages"])),
            "retrieval_s": round(time.time() - t0, 3),
            "context_chars": sum(len(r["text"]) for r in results),
            "reference_answer": q["reference_answer"],
        }
        if q["answerable"]:
            ranks = [n for n, r in enumerate(results, start=1) if is_relevant(r, q)]
            row["hit"] = int(bool(ranks))
            row["reciprocal_rank"] = round(1 / ranks[0], 3) if ranks else 0.0

        if not RETRIEVAL_ONLY:
            t1 = time.time()
            answer, row["context_chars"] = generate(llm, q["question"], results)
            row["generation_s"] = round(time.time() - t1, 2)
            row["answer"] = answer
            row["abstained"] = int(abstained(answer))
            if q["answerable"]:
                found = [fact_found(answer, alts) for alts in q["key_facts"]]
                row["key_fact_score"] = round(sum(found) / len(found), 2)
                row["correct"] = int(all(found) and not row["abstained"])
            else:
                row["correct"] = row["abstained"]          # correct = it refused to answer

        rows.append(row)
        print(f"  [{i:2}/{len(questions)}] {q['id']} {q['type']:<18} "
              f"hit={row.get('hit', '-')}  correct={row.get('correct', '-')}  "
              f"({row['retrieval_s'] + row.get('generation_s', 0):.1f}s)")

    # per-question CSV. If this run was saved before, I keep the manual marks for
    # questions whose answer is exactly the same, so a re-run does not erase my checking.
    run_file = RESULTS_DIR / f"{run}.csv"
    if run_file.exists():
        with open(run_file, newline="", encoding="utf-8-sig") as f:
            old = {r["id"]: r for r in csv.DictReader(f)}
        kept = 0
        for row in rows:
            prev = old.get(row["id"])
            if prev and prev.get("manual_correct", "").strip() and prev.get("answer", "") == row.get("answer", ""):
                row["manual_correct"] = prev["manual_correct"]
                kept += 1
        print(f"  Kept {kept} manual marks from the previous run of {run}")
    # The final mark is my manual mark where I entered one, otherwise the automatic one.
    for row in rows:
        if "correct" in row:
            manual = str(row.get("manual_correct", "")).strip()
            row["final"] = int(manual) if manual else row["correct"]
    with open(run_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    summary = {
        "run": run, "strategy": name, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "chunks_embedded": stats["chunks"], "avg_chunk_chars": round(stats["avg_chars"]),
        "questions": len(rows),
        "hit_rate": avg(r["hit"] for r in ans),
        "mrr": avg(r["reciprocal_rank"] for r in ans),
        "avg_context_chars": round(mean(r["context_chars"] for r in rows)),
        "avg_retrieval_ms": round(mean(r["retrieval_s"] for r in rows) * 1000, 1),
        "settings": settings,
    }
    if not RETRIEVAL_ONLY:
        summary.update({
            "answer_accuracy": avg(r["final"] for r in ans),
            "key_fact_score": avg(r["key_fact_score"] for r in ans),
            "abstention_accuracy": avg(r["final"] for r in una),
            "false_abstention_rate": avg(r["abstained"] for r in ans),
            "overall_accuracy": avg(r["final"] for r in rows),
            "avg_generation_s": avg(r["generation_s"] for r in rows),
        })

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    type_rows = [{"run": run, "strategy": name, "type": t, "questions": len(rs),
                  "hit_rate": avg(r["hit"] for r in rs if "hit" in r),
                  "accuracy": avg(r["final"] for r in rs if "final" in r)}
                 for t, rs in by_type.items()]
    return summary, type_rows


def save_merged(path: Path, new_rows: list[dict], fields: list[str], key):
    """Add new rows to a CSV, replacing older rows of the same run."""
    old = []
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            new_keys = {key(r) for r in new_rows}
            old = [r for r in csv.DictReader(f) if key(r) not in new_keys]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old + new_rows)


# ---------- main ----------
def main():
    chunk = f"chunk={CHUNK_SIZE}/{CHUNK_OVERLAP}, k={TOP_K}, clean={CLEAN_TEXT}"
    pc = (f"child={CHILD_SIZE}/{CHILD_OVERLAP}, parent_max={PARENT_MAX}, "
          f"child_k={CHILD_K}, parent_k={PARENT_K}, clean={CLEAN_TEXT}")
    selected = []
    if RUN_FIXED:
        selected.append(("Fixed-size", chunk, lambda: FixedSize(
            CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, CLEAN_TEXT)))
    if RUN_SECTION:
        selected.append(("Section-based", chunk, lambda: SectionBased(
            CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, CLEAN_TEXT)))
    if RUN_PARENT_CHILD:
        selected.append(("Parent-child", pc, lambda: ParentChild(
            CHILD_SIZE, CHILD_OVERLAP, PARENT_MAX, CHILD_K, PARENT_K, CLEAN_TEXT)))
    if not selected:
        print("All strategies are switched off - set at least one RUN_... = True.")
        return

    questions = json.loads((DATASET_DIR / QUESTIONS_FILE).read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(exist_ok=True)
    print(f"{len(questions)} questions | strategies: {', '.join(n for n, _, _ in selected)} | "
          f"{'RETRIEVAL ONLY' if RETRIEVAL_ONLY else 'retrieval + answers'}")

    llm = None
    if not RETRIEVAL_ONLY:
        llm = ChatOllama(model=config.LLM_MODEL, temperature=0, num_ctx=NUM_CTX)
        print("Warming up the LLM...")
        llm.invoke("Hello")

    summaries, type_rows = [], []
    start = time.time()
    for name, settings, make in selected:
        s, t = evaluate(make(), name, questions, llm, settings)
        summaries.append(s)
        type_rows += t

    save_merged(RESULTS_DIR / "summary.csv", summaries, SUMMARY_FIELDS, key=lambda r: r["run"])
    save_merged(RESULTS_DIR / "by_type.csv", type_rows,
                ["run", "strategy", "type", "questions", "hit_rate", "accuracy"],
                key=lambda r: (r["run"], r["type"]))

    # ---------- comparison table ----------
    cols = [("hit_rate", "Hit"), ("mrr", "MRR"), ("answer_accuracy", "AnsAcc"),
            ("abstention_accuracy", "Abstain"), ("overall_accuracy", "Overall"),
            ("avg_context_chars", "Ctx chars"), ("avg_generation_s", "Gen s")]
    print(f"\n{'=' * 70}\nCOMPARISON\n{'=' * 70}")
    print(f"{'strategy':<16}" + "".join(f"{label:>10}" for _, label in cols))
    for s in summaries:
        print(f"{s['strategy']:<16}" + "".join(f"{str(s.get(k, '-')):>10}" for k, _ in cols))

    print(f"\nBY QUESTION TYPE ({'hit rate' if RETRIEVAL_ONLY else 'answer accuracy'})")
    types = list(dict.fromkeys(r["type"] for r in type_rows))
    print(f"{'type':<20}" + "".join(f"{s['strategy']:>16}" for s in summaries))
    for t in types:
        line = f"{t:<20}"
        for s in summaries:
            r = next(x for x in type_rows if x["run"] == s["run"] and x["type"] == t)
            line += f"{str(r['hit_rate'] if RETRIEVAL_ONLY else r['accuracy']):>16}"
        print(line)

    print(f"\nTotal time: {(time.time() - start) / 60:.1f} min. "
          f"Results saved in {RESULTS_DIR.relative_to(LAB_ROOT)}")


if __name__ == "__main__":
    main()
