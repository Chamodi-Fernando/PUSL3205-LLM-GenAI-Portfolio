"""Part A exercise: the agent expanded with six desktop tools.

Run from the Lab-06-AI-Agents folder:
      python src/part_a_multi_tool_agent.py                 (local llama3.2:3b)
      python src/part_a_multi_tool_agent.py --model gemini  (Gemini, for comparison)
"""
import argparse

import config
from agent_core import chat_loop, get_llm, model_name
from tools.desktop_tools import DESKTOP_TOOLS

SYSTEM_PROMPT = f"""You are a desktop assistant on a Windows computer.
You can use these tools: calculator, get_current_datetime, write_in_notepad,
search_files, create_text_file and get_system_info.
Rules:
1. Use a tool whenever the request needs one (maths, today's date or time, Notepad,
   finding files, creating files, computer specifications). Do not guess these answers.
2. Pass folder paths exactly as the user wrote them.
3. If create_text_file is asked to save without a folder, the default folder is {config.SANDBOX_DIR}.
4. After the tool result comes back, answer in one or two short sentences based on it.
5. If no tool is needed (for example a greeting), just reply normally."""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ollama", "gemini"], default=config.LLM_PROVIDER)
    args = parser.parse_args()

    chat_loop(get_llm(args.model), DESKTOP_TOOLS, SYSTEM_PROMPT,
              title=f"Multi-tool desktop agent ({model_name(args.model)})",
              keep_history=False)   # Part A has no memory: each question is answered on its own
