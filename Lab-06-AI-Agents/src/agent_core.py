"""The shared agent: model setup and the agent execution loop.

Every part (A to D) uses run_agent(). Only the list of tools and the system prompt change.

How the loop works:
  1. The LLM gets the conversation plus a description of every tool (bind_tools).
  2. If it replies with tool calls, each tool is run in Python and its result is added
     to the conversation as a ToolMessage.
  3. The LLM is called again with those results. This repeats until it replies with
     plain text (the final answer) or MAX_STEPS is reached.
"""
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import config


def get_llm(provider: str | None = None):
    """Return the chat model that acts as the agent's 'brain'."""
    provider = provider or config.LLM_PROVIDER
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        # temperature 0 = the same answer each run, which makes the tests repeatable
        return ChatOllama(model=config.OLLAMA_MODEL, temperature=0, num_ctx=config.OLLAMA_NUM_CTX)
    if provider == "gemini":
        from dotenv import load_dotenv
        from langchain_google_genai import ChatGoogleGenerativeAI
        load_dotenv(config.BASE_DIR / ".env")   # reads GOOGLE_API_KEY
        # Temperature is left at Google's default: newer Gemini models are tuned for it
        # and can loop when it is forced to 0.
        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, max_retries=2)
    raise ValueError(f"Unknown provider: {provider}")


def model_name(provider: str | None = None) -> str:
    provider = provider or config.LLM_PROVIDER
    return config.OLLAMA_MODEL if provider == "ollama" else config.GEMINI_MODEL


def text_of(message) -> str:
    """Plain text of a message. Gemini can return a list of parts instead of one string."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


def run_agent(llm, tools, user_input: str, system_prompt: str,
              history: list | None = None, max_steps: int = config.MAX_STEPS,
              verbose: bool = True, approve=None) -> dict:
    """Run one user message through the agent loop.

    history  : earlier messages of this chat (short-term memory). It is updated in place.
    approve  : optional function(tool_name, args) -> bool, asked before a tool runs.
               Used in Part D so a calendar event is only created after a 'yes'.
    Returns the final answer plus a trace of every tool call, for the test results.
    """
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)     # step: register the tools with the LLM

    history = history if history is not None else []
    messages = [SystemMessage(content=system_prompt), *history, HumanMessage(content=user_input)]
    new_start = 1 + len(history)               # messages added in this turn start here

    trace, start = [], time.time()
    answer, steps = "", 0
    for steps in range(1, max_steps + 1):
        ai: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai)

        if not ai.tool_calls:                  # no tool needed: this is the final answer
            answer = text_of(ai)
            break

        for call in ai.tool_calls:
            name, args = call["name"], call.get("args", {})
            if verbose:
                print(f"  -> tool call: {name}({args})")

            if name not in tools_by_name:      # small models sometimes invent tool names
                result = f"Error: there is no tool called '{name}'."
            elif approve is not None and not approve(name, args):
                result = "The user did not approve this action, so it was not carried out."
            else:
                try:
                    result = tools_by_name[name].invoke(args)
                except Exception as e:         # a failing tool should not crash the agent
                    result = f"Error while running {name}: {e}"

            result = str(result)
            if verbose:
                print(f"     result: {result[:200]}{'...' if len(result) > 200 else ''}")
            trace.append({"tool": name, "args": args, "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=call["id"], name=name))
    else:
        answer = answer or "I stopped because the step limit was reached."

    # Keep this turn in the chat history (user message, tool calls/results, answer)
    history.extend(messages[new_start:])

    return {
        "answer": answer,
        "tools_called": [t["tool"] for t in trace],
        "trace": trace,
        "steps": steps,
        "seconds": round(time.time() - start, 2),
    }


def chat_loop(llm, tools, system_prompt: str, title: str, approve=None, keep_history=True,
              after_turn=None, commands=None):
    """Simple terminal chat used by every part's script. Type 'exit' to quit.

    after_turn : function(user_input, answer) run after each reply (Part B saves to SQLite)
    commands   : extra typed commands, e.g. {"/memory": show_memory}
    """
    commands = commands or {}
    extra = f" Commands: {', '.join(commands)}." if commands else ""
    print(f"\n{title}\nType 'exit' to quit.{extra}")
    history = [] if keep_history else None
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        if user_input in commands:
            commands[user_input]()
            continue
        result = run_agent(llm, tools, user_input, system_prompt,
                           history=history if keep_history else [], approve=approve)
        if after_turn:
            after_turn(user_input, result["answer"])
        print(f"\nAgent: {result['answer']}")
        print(f"[{result['seconds']}s, {result['steps']} LLM call(s), "
              f"tools: {', '.join(result['tools_called']) or 'none'}]")
