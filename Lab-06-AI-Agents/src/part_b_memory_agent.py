"""Part B: an agent with memory (SQLite), with two tools: calculator and memory_search.

Run from the Lab-06-AI-Agents folder:
      python src/part_b_memory_agent.py               (with memory)
      python src/part_b_memory_agent.py --no-memory   (same agent without memory, for comparison)
      add  --model gemini  to use Gemini instead of llama3.2:3b

Two kinds of memory are used:
  - short-term: the chat history of the current session (lost when the program closes)
  - long-term : facts the user said, saved in data/memory.db and found with memory_search
To see the long-term memory working, tell the agent something, type 'exit', start the
script again and ask about it. Type /memory to list what is stored.
"""
import argparse

import config
from agent_core import chat_loop, get_llm, model_name
from tools.desktop_tools import quick_calculator
from tools.memory_tools import MemoryStore, make_memory_search_tool

PROMPT_WITH_MEMORY = """You are a friendly personal assistant with a long-term memory.
Tools: calculator (for any arithmetic) and memory_search (facts the user told you before).
Rules:
1. Everything the user tells you is saved to memory automatically. When the user only
   shares a fact, reply briefly and naturally (for example "Nice to meet you, Alex!").
   Do not call any tool for that.
2. When the user asks about themselves or something they told you before, call
   memory_search first and answer only from what it returns.
3. If memory_search does not contain the answer, say you do not know yet. Never guess.
4. Use the calculator for arithmetic instead of working it out yourself.
5. Keep answers short."""

PROMPT_NO_MEMORY = """You are a friendly assistant. Tool: calculator (for any arithmetic).
Use the calculator for arithmetic. If you are asked something you cannot know, say so.
Keep answers short."""


def build_agent(memory: bool = True, db_path=None):
    """Return (tools, system_prompt, after_turn) for the agent with or without memory."""
    if not memory:
        return [quick_calculator], PROMPT_NO_MEMORY, None

    store = MemoryStore(db_path or config.DATA_DIR / "memory.db")

    def after_turn(user_input: str, answer: str):
        store.save(user_input)       # questions are skipped inside save()

    tools = [quick_calculator, make_memory_search_tool(store)]
    return tools, PROMPT_WITH_MEMORY, after_turn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ollama", "gemini"], default=config.LLM_PROVIDER)
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()

    tools, prompt, after_turn = build_agent(memory=not args.no_memory)
    commands = {}
    if not args.no_memory:
        store = MemoryStore(config.DATA_DIR / "memory.db")

        def show_memory():
            rows = store.all()
            print("\nStored in data/memory.db:" if rows else "\nThe memory is empty.")
            for i, content, created in rows:
                print(f"  {i}. {content}   ({created})")

        commands["/memory"] = show_memory

    label = "WITHOUT memory" if args.no_memory else "with SQLite memory"
    chat_loop(get_llm(args.model), tools, prompt,
              title=f"Part B agent {label} ({model_name(args.model)})",
              keep_history=not args.no_memory,   # the no-memory agent forgets every turn
              after_turn=after_turn, commands=commands)
