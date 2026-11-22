"""Part D: the RAG agent from Part C plus two Google Calendar tools.

Tools: calculator, memory_search, rag_search, get_calendar_events, create_calendar_event.
Before an event is created, the script shows its details and asks for a yes/no
(human approval), so the agent cannot add events on its own.

Run from the Lab-06-AI-Agents folder:
      python src/part_d_calendar_agent.py
      add  --model gemini  to use Gemini instead of llama3.2:3b
Needs credentials.json from Google Cloud Console (see the README). On the first run a
browser window opens to sign in to Google; after that token.json is reused.
"""
import argparse
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import config
from agent_core import chat_loop, get_llm, model_name
from part_c_rag_agent import SYSTEM_PROMPT as PART_C_PROMPT
from part_c_rag_agent import build_agent as build_part_c
from tools.calendar_tools import CALENDAR_TOOLS, ask_approval, get_service


def calendar_prompt() -> str:
    """Part C's prompt plus calendar rules. Today's date is filled in so the model can
    turn "tomorrow" or "next Monday" into a real date."""
    now = datetime.now(ZoneInfo(config.TIMEZONE))
    tomorrow = now + timedelta(days=1)
    return PART_C_PROMPT + f"""
Calendar tools:
- get_calendar_events: the user's schedule for one day (date YYYY-MM-DD, empty = today).
- create_calendar_event: adds an event (title, date YYYY-MM-DD, start_time HH:MM 24-hour,
  duration_minutes). The user is asked to approve it before it is created.
Calendar rules:
8. Today is {now:%A %d %B %Y} ({now:%Y-%m-%d}), tomorrow is {tomorrow:%Y-%m-%d}, and the
   time zone is {config.TIMEZONE}. Work out exact dates from this.
9. Convert times to 24-hour format, for example 3 pm -> 15:00.
10. If the event needs information from the handbook or memory, get it with that tool first,
    then create the event using the real result.
11. If the tool says the user did not approve, tell the user the event was not created."""


def build_agent(db_path=None):
    """Return (tools, system_prompt, after_turn)."""
    tools, _, after_turn = build_part_c(db_path)
    return tools + CALENDAR_TOOLS, calendar_prompt(), after_turn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ollama", "gemini"], default=config.LLM_PROVIDER)
    args = parser.parse_args()

    get_service()          # sign in to Google first (opens the browser on the first run)
    tools, prompt, after_turn = build_agent()
    chat_loop(get_llm(args.model), tools, prompt,
              title=f"Part D calendar agent ({model_name(args.model)})",
              approve=ask_approval, after_turn=after_turn)
