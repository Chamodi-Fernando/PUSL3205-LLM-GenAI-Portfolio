"""Part A: a calculator agent, built step by step as in the lab sheet.

This first agent is kept in one file so each step of the sheet is easy to follow.
The later parts reuse the same ideas from agent_core.py and tools/.

Run from the Lab-06-AI-Agents folder:  python src/part_a_calculator_agent.py
"""
# Step 3: import the libraries
import ast
import operator
import subprocess
import time

import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# Step 4: initialise the LLM (local llama3.2:3b through Ollama)
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# Step 5: create the calculator tool
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def safe_eval(expr: str) -> float:
    """Work out + - * / without eval(), so the LLM cannot make Python run other code."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / are allowed")
    return walk(ast.parse(expr, mode="eval").body)


@tool
def calculator(expression: str) -> str:
    """Calculate a maths expression such as "25 * 4". Opens Windows Calculator, types the calculation and returns the result."""
    expr = expression.replace("×", "*").replace("÷", "/").replace(" ", "")
    try:
        result = safe_eval(expr)
    except Exception as e:
        return f"Error: could not calculate '{expression}' ({e})"

    # Open Calculator, wait for its window, then type the calculation like a person would
    subprocess.Popen("calc.exe")
    for _ in range(20):
        windows = gw.getWindowsWithTitle("Calculator")
        if windows:
            try:
                windows[0].activate()
            except Exception:
                pass
            time.sleep(1)
            pyautogui.press("esc")
            pyautogui.write(expr, interval=0.1)
            pyautogui.press("enter")
            break
        time.sleep(0.3)

    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


# Step 6: register the tool with the LLM
tools = {"calculator": calculator}
llm_with_tools = llm.bind_tools([calculator])

SYSTEM_PROMPT = ("You are a helpful assistant. For any arithmetic, call the calculator tool "
                 "and then give the user the result in one short sentence.")


# Step 7: the agent execution loop
def run_agent(user_input: str, max_steps: int = 5) -> str:
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]
    for _ in range(max_steps):
        ai = llm_with_tools.invoke(messages)     # the LLM decides: answer, or call a tool
        messages.append(ai)
        if not ai.tool_calls:                    # no tool call means this is the final answer
            return ai.content
        for call in ai.tool_calls:               # run every tool the LLM asked for
            print(f"  -> {call['name']}({call['args']})")
            if call["name"] in tools:
                result = tools[call["name"]].invoke(call["args"])
            else:
                result = f"Error: unknown tool {call['name']}"
            print(f"     result: {result}")
            # the result goes back to the LLM so it can write the answer
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: step limit reached."


# Step 8: run and test
if __name__ == "__main__":
    print("Calculator agent (llama3.2:3b). Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            start = time.time()
            print(f"Agent: {run_agent(question)}  [{time.time() - start:.1f}s]")
