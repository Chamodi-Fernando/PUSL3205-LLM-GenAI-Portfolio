"""Part A tools: calculator, date and time, Notepad, file search, file creation, system info.

The docstring of each tool is what the LLM reads when it decides which tool to call,
so it is written as a short instruction for the model.
pyautogui and pygetwindow only work on Windows with a desktop, so they are imported
inside the functions that need them.
"""
import ast
import operator
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

import config

# ---------------------------------------------------------------- helpers

# Only these operators are allowed, so the calculator can never run other Python code
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


KNOWN_EXTENSIONS = {"pdf", "txt", "docx", "doc", "xlsx", "csv", "png", "jpg", "jpeg",
                    "py", "ipynb", "md", "pptx", "zip", "json", "mp4", "mp3"}


def normalise_expression(expression: str) -> str:
    """Turn symbols people type (×, ÷, x, ^) into Python operators."""
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expr)   # 25 x 4 -> 25*4
    return expr.replace(",", "").strip()


def safe_eval(expression: str) -> float:
    """Evaluate +, -, *, /, **, % and brackets without using eval()."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / ** % ( ) are allowed")
    return walk(ast.parse(normalise_expression(expression), mode="eval").body)


def format_number(value) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{value:,.6g}" if isinstance(value, float) else str(value)


def open_app(command: str, window_title: str, wait_seconds: float = 8):
    """Start a Windows program and bring its window to the front. Returns the window or None."""
    import pygetwindow as gw

    subprocess.Popen(command)
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        windows = gw.getWindowsWithTitle(window_title)
        if windows:
            win = windows[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
            except Exception:
                # pygetwindow sometimes raises even when the window did come to the front
                pass
            time.sleep(1)          # give the window time to accept key presses
            return win
        time.sleep(0.3)
    return None


# ---------------------------------------------------------------- tools

@tool(parse_docstring=True)
def calculator(expression: str) -> str:
    """Calculate a maths expression. Opens Windows Calculator, types the calculation and returns the result. Use this for any arithmetic.

    Args:
        expression: The calculation using numbers and + - * / ( ), for example "25 * 4".
    """
    try:
        result = safe_eval(expression)
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as e:
        return f"Error: could not calculate '{expression}' ({e})."

    # Show the calculation in the real Calculator app (Standard mode understands digits + - * / .)
    shown = "not shown in the Calculator app"
    expr = normalise_expression(expression).replace(" ", "")
    if re.fullmatch(r"[0-9.+\-*/]+", expr):
        try:
            import pyautogui
            if open_app("calc.exe", "Calculator"):
                pyautogui.press("esc")                 # clear any old value
                pyautogui.write(expr, interval=0.08)
                pyautogui.press("enter")
                shown = "shown in the Calculator app"
        except Exception as e:
            shown = f"Calculator app could not be used ({e})"
    return f"{expression} = {format_number(result)} ({shown})"


@tool("calculator", parse_docstring=True)
def quick_calculator(expression: str) -> str:
    """Calculate a maths expression and return the result. Use this for any arithmetic.

    Args:
        expression: The calculation using numbers and + - * / ( ), for example "25 * 4".
    """
    # Same maths as calculator above, but without opening the Calculator app.
    # Parts B to D use this so the tests do not keep opening windows.
    try:
        return f"{expression} = {format_number(safe_eval(expression))}"
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as e:
        return f"Error: could not calculate '{expression}' ({e})."


@tool
def get_current_datetime() -> str:
    """Get the current date, day of the week and time. Use this for questions about today's date or the time."""
    now = datetime.now(ZoneInfo(config.TIMEZONE))
    return now.strftime(f"%A, %d %B %Y, %I:%M %p ({config.TIMEZONE})")


@tool(parse_docstring=True)
def write_in_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text into it.

    Args:
        text: The exact text to type into Notepad.
    """
    import pyautogui

    if not open_app("notepad.exe", "Notepad"):
        return "Error: Notepad did not open."
    pyautogui.write(text, interval=0.03)
    return f"Opened Notepad and wrote: {text}"


@tool(parse_docstring=True)
def search_files(directory: str, pattern: str) -> str:
    """Search a folder (and its subfolders) for files by name or extension.

    Args:
        directory: Full path of the folder to search, for example "D:\\Documents".
        pattern: A file extension such as "pdf" or ".pdf", or part of a file name such as "report".
    """
    folder = Path(directory.strip().strip('"')).expanduser()
    if not folder.is_dir():
        return f"Error: the folder '{folder}' does not exist."

    p = pattern.strip().strip('"')
    if "*" in p or "?" in p:
        glob = p
    elif p.startswith(".") or p.lower() in KNOWN_EXTENSIONS:
        glob = f"*.{p.lstrip('.')}"            # an extension
    else:
        glob = f"*{p}*"                        # part of a name

    found, limit = [], 50
    try:
        for path in folder.rglob(glob):
            if path.is_file():
                found.append(str(path))
                if len(found) >= limit:
                    break
    except PermissionError:
        pass                                   # skip folders Windows does not let us read

    if not found:
        return f"No files matching '{glob}' were found in {folder}."
    more = f" (showing the first {limit})" if len(found) >= limit else ""
    return f"Found {len(found)} file(s) matching '{glob}' in {folder}{more}:\n" + "\n".join(found)


@tool(parse_docstring=True)
def create_text_file(filename: str, content: str, directory: str = "") -> str:
    """Create a new text file with the given content.

    Args:
        filename: Name of the file, for example "test.txt".
        content: The text to write inside the file.
        directory: Full path of the folder to save it in. Leave empty to use the default sandbox folder.
    """
    name = Path(filename.strip().strip('"')).name      # drop any folder part from the name
    if not name:
        return "Error: no file name was given."
    if Path(name).suffix.lower() not in {".txt", ".md", ".csv"}:
        name += ".txt"                                  # only plain text files are created

    folder = Path(directory.strip().strip('"')).expanduser() if directory.strip() else config.SANDBOX_DIR
    if not folder.is_dir():
        return f"Error: the folder '{folder}' does not exist."

    path = folder / name
    if path.exists():                                   # never overwrite the user's files
        return f"Error: {path} already exists, so it was not changed."
    path.write_text(content, encoding="utf-8")
    return f"Created {path} containing: {content}"


@tool
def get_system_info() -> str:
    """Get this computer's specifications: operating system, processor, CPU cores and memory (RAM)."""
    import psutil

    mem = psutil.virtual_memory()
    return "\n".join([
        f"Operating system: {platform.system()} {platform.release()} (version {platform.version()})",
        f"Architecture: {platform.machine()}",
        f"Processor: {platform.processor() or 'unknown'}",
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical",
        f"Memory: {mem.total / 1024**3:.1f} GB total, {mem.available / 1024**3:.1f} GB available",
    ])


DESKTOP_TOOLS = [calculator, get_current_datetime, write_in_notepad,
                 search_files, create_text_file, get_system_info]
