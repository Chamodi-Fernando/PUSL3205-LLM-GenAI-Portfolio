"""Shared settings for the Lab 06 agents (Parts A to D)."""
from pathlib import Path
from dotenv import load_dotenv
import os

# Folders. config.py lives in src/, so BASE_DIR is the Lab-06-AI-Agents folder one level up.
BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
SANDBOX_DIR = DATA_DIR / "sandbox"        # the File Creation tool writes here by default
RESULTS_DIR = BASE_DIR / "results"

# Lab 05 is reused in Part C (same PDFs and the same Chroma database)
LAB05_DIR = REPO_DIR / "Lab-05-RAG-Pipeline"
LAB05_PDF_DIR = LAB05_DIR / "data" / "pdfs"

# Which LLM drives the agent: "ollama" (local, the main runs) or "gemini" (comparison).
# Can be changed per run with  --model gemini
LLM_PROVIDER = "ollama"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_NUM_CTX = 8192   # context window in tokens; multi-hop RAG puts several sets of chunks in one chat
GEMINI_MODEL = "gemini-3.7-flash"   # python src/check_setup.py lists the Flash models this key can use

# Agent loop
MAX_STEPS = 6          # most LLM calls allowed for one user message (stops endless tool loops)
TIMEZONE = "Asia/Colombo"

# Part D: which Google Calendar to use. A separate test calendar keeps the agent's test
# events out of the real one. Its Calendar ID (Google Calendar > calendar settings >
# Integrate calendar) is kept in .env as CALENDAR_ID, so it is not pushed to GitHub.
# Without it, "primary" (the main calendar of the signed-in account) is used.
load_dotenv(BASE_DIR / ".env")
CALENDAR_ID = os.getenv("CALENDAR_ID") or "primary"