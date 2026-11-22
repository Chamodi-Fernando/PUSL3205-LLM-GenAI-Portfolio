"""Part C: a RAG-powered agent with three tools: calculator, memory_search and rag_search.

Run from the Lab-06-AI-Agents folder:
      python src/part_c_rag_agent.py
      add  --model gemini  to use Gemini instead of llama3.2:3b
Needs the Lab 05 Chroma database (Lab-05-RAG-Pipeline/chroma_db) and the
qwen3-embedding:0.6b model in Ollama. Type /memory to list the stored memories.
"""
import argparse

import config
from agent_core import chat_loop, get_llm, model_name
from tools.desktop_tools import quick_calculator
from tools.memory_tools import MemoryStore, make_memory_search_tool
from tools.rag_tools import rag_search

SYSTEM_PROMPT = """You are the NSBM University Assistant with a long-term memory.
Tools:
- rag_search: searches the NSBM Faculty of Computing handbook (degrees, modules, module
  codes, years, credits, internships, contacts, careers).
- memory_search: facts the user told you in earlier conversations.
- calculator: arithmetic.
Rules:
1. Everything the user tells you is saved to memory automatically. When the user only
   shares a fact, reply briefly and naturally. Do not call any tool for that.
2. For any question about NSBM, its degrees or modules, call rag_search and answer only
   from the passages it returns. Mention the page number you used, like (page 14).
3. If a question has several parts or compares things, call rag_search separately for
   each part, then combine the results.
4. If the question depends on the user (for example "my degree"), call memory_search first,
   then use what you find in the rag_search query.
5. Use the calculator for arithmetic, including numbers found in the handbook.
6. If the passages do not contain the answer, say: "I couldn't find that in the handbook."
   Never invent module codes, years or other details.
7. For general questions that are not about NSBM or the user, answer normally without tools."""


def build_agent(db_path=None):
    """Return (tools, system_prompt, after_turn)."""
    store = MemoryStore(db_path or config.DATA_DIR / "memory.db")

    def after_turn(user_input: str, answer: str):
        store.save(user_input)

    tools = [quick_calculator, make_memory_search_tool(store), rag_search]
    return tools, SYSTEM_PROMPT, after_turn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ollama", "gemini"], default=config.LLM_PROVIDER)
    args = parser.parse_args()

    tools, prompt, after_turn = build_agent()
    store = MemoryStore(config.DATA_DIR / "memory.db")

    def show_memory():
        rows = store.all()
        print("\nStored in data/memory.db:" if rows else "\nThe memory is empty.")
        for i, content, created in rows:
            print(f"  {i}. {content}   ({created})")

    chat_loop(get_llm(args.model), tools, prompt,
              title=f"Part C RAG agent ({model_name(args.model)})",
              after_turn=after_turn, commands={"/memory": show_memory})
