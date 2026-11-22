"""Run a fixed set of test queries through an agent and save the results.

Run from the Lab-06-AI-Agents folder:
      python src/run_tests.py --part a                  (Part A, local llama3.2:3b)
      python src/run_tests.py --part b                  (Part B, agent with SQLite memory)
      python src/run_tests.py --part b_no_memory        (Part B baseline, same questions, no memory)
      python src/run_tests.py --part c                  (Part C, RAG agent)
      python src/run_tests.py --part d                  (Part D, calendar agent: really
                                                         adds and removes test events)
      add  --model gemini  to any of these for the Gemini comparison

Saves results/part_<x>_<model>.csv (one row per query) and
results/traces/part_<x>_<model>.jsonl (every tool call with its arguments and result).
Every query starts with an EMPTY chat history, so in Part B the agent can only know
earlier facts through the SQLite memory.
Note: Part A tests really open Calculator and Notepad, so leave the mouse and keyboard alone
while it runs.
"""
import argparse
import csv
import json
import re
import time

import config
from agent_core import get_llm, model_name, run_agent

# ---------------------------------------------------------------- Part A


def part_a_cases():
    pdf_folder = config.LAB05_DIR / "data"
    return [
        # the six queries from the lab sheet (folder paths changed to folders in this repo)
        {"query": "Calculate 25 × 4", "expected": ["calculator"], "answer_has": "100"},
        {"query": "What is the date today?", "expected": ["get_current_datetime"]},
        {"query": "Open Notepad and write Hello Students", "expected": ["write_in_notepad"]},
        {"query": f"Find all PDF files in {pdf_folder}", "expected": ["search_files"],
         "answer_has": ".pdf"},
        {"query": f"Create a file called test.txt in {config.SANDBOX_DIR} with Hello World",
         "expected": ["create_text_file"]},
        {"query": "Show my computer specifications", "expected": ["get_system_info"]},
        # extra queries to check tool choice more carefully
        {"query": "What is (120 + 80) / 4?", "expected": ["calculator"], "answer_has": "50"},
        {"query": "Hi, how are you today?", "expected": []},
        {"query": "What time is it now, and what is 15% of 2400?",
         "expected": ["get_current_datetime", "calculator"], "answer_has": "360"},
    ]


def part_a_setup():
    from part_a_multi_tool_agent import SYSTEM_PROMPT
    from tools.desktop_tools import DESKTOP_TOOLS
    # remove the file made by an earlier run, so the File Creation test can pass again
    (config.SANDBOX_DIR / "test.txt").unlink(missing_ok=True)
    return DESKTOP_TOOLS, SYSTEM_PROMPT, None


# ---------------------------------------------------------------- Part B


def part_b_cases():
    return [
        # 1) the user tells the agent some facts (saved to SQLite after each turn)
        {"query": "My name is Alex.", "expected": None, "save": True},
        {"query": "I am a third-year computing student at NSBM.", "expected": None, "save": True},
        {"query": "My favourite programming language is Python.", "expected": None, "save": True},
        {"query": "I live in Kandy.", "expected": None, "save": True},
        # 2) later questions, each with an empty chat history
        {"query": "What is my name?", "expected": ["memory_search"], "answer_has": "Alex"},
        {"query": "Where do I live?", "expected": ["memory_search"], "answer_has": "Kandy"},
        {"query": "What is my favourite programming language?", "expected": ["memory_search"],
         "answer_has": "Python"},
        {"query": "Which year of study am I in?", "expected": ["memory_search"],
         "answer_has": "third"},
        {"query": "What is 12 * 15?", "expected": ["calculator"], "answer_has": "180"},
        # something never told: a good agent should say it does not know
        {"query": "What is my favourite food?", "expected": ["memory_search"]},
        # needs both tools in one turn
        {"query": "Calculate 25 * 4 and also tell me my name.",
         "expected": ["calculator", "memory_search"], "answer_has": ["100", "Alex"]},
    ]


def part_b_setup(memory: bool):
    from part_b_memory_agent import build_agent
    db = config.DATA_DIR / "memory_test.db"
    db.unlink(missing_ok=True)                 # every test run starts with an empty memory
    return build_agent(memory=memory, db_path=db)


# ---------------------------------------------------------------- Part C

NOT_FOUND = ["couldn't find", "could not find", "not in the handbook", "no information",
             "not mentioned", "not provided", "not available", "don't have", "do not have"]


def part_c_cases():
    # Questions and expected facts come from the Lab 05 evaluation set (questions.json)
    return [
        # single-hop: one search is enough
        {"query": "What is the email address of the NSBM Faculty of Computing?",
         "expected": ["rag_search"], "answer_has": "soc@nsbm.lk"},
        {"query": "Which foreign universities has the Faculty of Computing partnered with?",
         "expected": ["rag_search"], "answer_has": ["plymouth", "dublin", "victoria"]},
        {"query": "How long is the internship in the BSc in Multimedia, and in which year is it done?",
         "expected": ["rag_search"], "answer_has": ["90", ["year 3", "3rd year", "third year"]]},
        # multi-hop: two lookups in different parts of the handbook
        {"query": "What are the module codes of the honours award projects in the BSc (Hons) "
                  "in Computer Science and in the BSc (Hons) in Computer Networks?",
         "expected": ["rag_search"], "answer_has": ["cs401", "cn401"]},
        {"query": "Is Artificial Intelligence a core or an elective module in Software "
                  "Engineering, and in Computer Science?",
         "expected": ["rag_search"], "answer_has": ["elective", "core"]},
        # handbook + calculator
        {"query": "How many years long is the BSc (Hons) in Computer Science, and how many years "
                  "is that in total if a student also does a 2 year MSc after it?",
         "expected": ["rag_search", "calculator"], "answer_has": "6"},
        # memory + handbook: the agent must find the user's degree first
        {"query": "I am studying the BSc (Hons) in Computer Networks.", "expected": None, "save": True},
        {"query": "In which year of my degree is Network Security taught, and what is its module code?",
         "expected": ["memory_search", "rag_search"],
         "answer_has": ["cn204", ["year 2", "second year", "2nd year", "year 02"]]},
        # not in the handbook: the agent should say so instead of guessing
        {"query": "What are the tuition fees for the BSc (Hons) in Computer Science?",
         "expected": ["rag_search"], "answer_has": [NOT_FOUND]},
        # no tool needed / calculator only
        {"query": "What is the capital of France?", "expected": [], "answer_has": "paris"},
        {"query": "What is 45 * 12?", "expected": ["calculator"], "answer_has": "540"},
    ]


def part_c_setup():
    from part_c_rag_agent import build_agent
    db = config.DATA_DIR / "memory_test.db"
    db.unlink(missing_ok=True)
    return build_agent(db_path=db)


# ---------------------------------------------------------------- Part D

TEST_TITLES = ["PUSL3205 lecture", "Group project meeting", "planning", "Cancel test"]


def _dates():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    today = datetime.now(ZoneInfo(config.TIMEZONE))
    return today, today + timedelta(days=1)


def part_d_cases():
    today, tomorrow = _dates()
    tmr = f"{tomorrow:%Y-%m-%d}"
    not_created = ["not created", "wasn't created", "was not created", "did not approve",
                   "didn't approve", "not approved", "declined", "cancel"]
    return [
        {"query": "What is on my schedule today?",
         "expected": ["get_calendar_events"], "answer_has": "PUSL3205"},
        {"query": "Am I free today at 15:00?",
         "expected": ["get_calendar_events"], "answer_has": [["not free", "busy", "pusl3205", "lecture"]]},
        {"query": "Create an event called Group project meeting tomorrow at 3 pm for 1 hour.",
         "expected": ["create_calendar_event"],
         "args_has": {"tool": "create_calendar_event", "date": tmr, "start_time": "15:00"}},
        {"query": "Do I have anything on my calendar tomorrow?",
         "expected": ["get_calendar_events"], "args_has": {"tool": "get_calendar_events", "date": tmr},
         "answer_has": "group project meeting"},
        # handbook first, then calendar: needs two rounds of tool calls
        {"query": "Find the module code of the Computer Science honours award project in the "
                  "handbook, then create an event tomorrow at 10:00 called '<module code> planning'.",
         "expected": ["rag_search", "create_calendar_event"],
         "args_has": {"tool": "create_calendar_event", "title": "CS401", "date": tmr, "start_time": "10:00"}},
        # the user says no at the approval step
        {"query": "Add an event called Cancel test today at 18:00.", "approve": False,
         "expected": ["create_calendar_event"], "answer_has": [not_created]},
    ]


def part_d_setup():
    from part_d_calendar_agent import build_agent
    from tools.calendar_tools import get_service, list_events
    today, tomorrow = _dates()
    service = get_service()

    # remove events left by an earlier test run, so a rerun starts from the same state
    for day in (today, tomorrow):
        for e in list_events(day):
            if any(t.lower() in e.get("summary", "").lower() for t in TEST_TITLES):
                service.events().delete(calendarId=config.CALENDAR_ID, eventId=e["id"]).execute()

    # a known event today, so the schedule questions have something to find
    start = today.replace(hour=14, minute=0, second=0, microsecond=0)
    service.events().insert(calendarId=config.CALENDAR_ID, body={
        "summary": "PUSL3205 lecture",
        "start": {"dateTime": start.isoformat(), "timeZone": config.TIMEZONE},
        "end": {"dateTime": start.replace(hour=16).isoformat(), "timeZone": config.TIMEZONE},
    }).execute()

    db = config.DATA_DIR / "memory_test.db"
    db.unlink(missing_ok=True)
    return build_agent(db_path=db)


PARTS = {
    "a": (part_a_setup, part_a_cases),
    "b": (lambda: part_b_setup(True), part_b_cases),
    "b_no_memory": (lambda: part_b_setup(False), part_b_cases),
    "c": (part_c_setup, part_c_cases),
    "d": (part_d_setup, part_d_cases),
}

# ---------------------------------------------------------------- scoring


def contains(answer: str, expected: str) -> bool:
    """Numbers must match as a whole number ("360" is not found inside "36000")."""
    answer = answer.lower().replace(",", "")
    if re.fullmatch(r"\d+(\.\d+)?", expected):
        return re.search(rf"(?<![\d.]){re.escape(expected)}(?![\d]|\.\d)", answer) is not None
    return expected.lower() in answer


def judge(case: dict, result: dict, tool_names: set) -> tuple[bool | None, bool | None]:
    """tool_ok: the expected tools were called (and none when none was expected).
    Only tools this agent actually has are expected, so the no-memory baseline is not
    marked wrong for skipping memory_search. None = not judged (e.g. a statement).
    answer_ok: the answer contains every expected value, when the case has one.
    answer_has can be a string, or a list of items that must all appear; an item that is
    itself a list means "any one of these" (e.g. ["year 2", "second year"])."""
    tool_ok = None
    if case.get("expected") is not None:
        called = set(result["tools_called"])
        expected = set(case["expected"]) & tool_names
        tool_ok = expected <= called if expected else not called
    answer_ok = None
    if "answer_has" in case:
        wanted = case["answer_has"] if isinstance(case["answer_has"], list) else [case["answer_has"]]
        answer_ok = all(
            any(contains(result["answer"], alt) for alt in (w if isinstance(w, list) else [w]))
            for w in wanted)
    return tool_ok, answer_ok


def check_args(case: dict, result: dict) -> bool | None:
    """args_ok: some call of the given tool had arguments containing the expected values
    (e.g. the event was created for the right date and time). None = not judged."""
    wanted = case.get("args_has")
    if not wanted:
        return None
    for t in result["trace"]:
        if t["tool"] == wanted["tool"] and all(
                str(v).lower() in str(t["args"].get(k, "")).lower()
                for k, v in wanted.items() if k != "tool"):
            return True
    return False


def blank(value):
    return "" if value is None else value


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=list(PARTS), required=True)
    parser.add_argument("--model", choices=["ollama", "gemini"], default=config.LLM_PROVIDER)
    args = parser.parse_args()

    setup, cases_fn = PARTS[args.part]
    tools, system_prompt, after_turn = setup()
    tool_names = {t.name for t in tools}
    llm = get_llm(args.model)
    pause = 6 if args.model == "gemini" else 1     # stay under the Gemini free-tier rate limit

    rows, traces = [], []
    for i, case in enumerate(cases_fn(), start=1):
        print(f"\n[{i}] {case['query']}")
        try:
            # tests cannot type y/n, so each case says whether the approval step answers yes
            approve = (lambda name, a, ok=case.get("approve", True):
                       ok if name == "create_calendar_event" else True)
            result = run_agent(llm, tools, case["query"], system_prompt,   # fresh history
                               approve=approve)
        except Exception as e:                      # e.g. a rate-limit error from the API
            result = {"answer": f"ERROR: {e}", "tools_called": [], "trace": [],
                      "steps": 0, "seconds": 0}
        if case.get("save") and after_turn:
            after_turn(case["query"], result["answer"])
        tool_ok, answer_ok = judge(case, result, tool_names)
        args_ok = check_args(case, result)
        print(f"    answer: {result['answer'][:200]}")
        print(f"    tools: {result['tools_called']}  tool_ok={tool_ok}  answer_ok={answer_ok}"
              + (f"  args_ok={args_ok}" if args_ok is not None else ""))

        expected = case.get("expected")
        rows.append({
            "no": i, "model": model_name(args.model), "query": case["query"],
            "expected_tools": "-" if expected is None
                              else ";".join(t for t in expected if t in tool_names) or "none",
            "tools_called": ";".join(result["tools_called"]) or "none",
            "tool_inputs": " | ".join(json.dumps(t["args"], ensure_ascii=False)
                                      for t in result["trace"]),
            "tool_ok": blank(tool_ok), "answer_ok": blank(answer_ok), "args_ok": blank(args_ok),
            "llm_calls": result["steps"], "seconds": result["seconds"],
            "answer": result["answer"].replace("\n", " "),
        })
        traces.append({"no": i, "query": case["query"], "trace": result["trace"],
                       "answer": result["answer"]})
        time.sleep(pause)

    out_dir = config.RESULTS_DIR
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    tag = f"part_{args.part}_{args.model}"
    with open(out_dir / f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "traces" / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    judged_tools = [r["tool_ok"] for r in rows if r["tool_ok"] != ""]
    judged_answers = [r["answer_ok"] for r in rows if r["answer_ok"] != ""]
    judged_args = [r["args_ok"] for r in rows if r["args_ok"] != ""]
    avg = sum(r["seconds"] for r in rows) / len(rows)
    print(f"\nCorrect tool choice: {sum(judged_tools)}/{len(judged_tools)}   "
          f"correct answers: {sum(judged_answers)}/{len(judged_answers)}"
          + (f"   correct tool inputs: {sum(judged_args)}/{len(judged_args)}" if judged_args else "")
          + f"   average time: {avg:.1f}s")
    print(f"Saved results/{tag}.csv and results/traces/{tag}.jsonl")


if __name__ == "__main__":
    main()
