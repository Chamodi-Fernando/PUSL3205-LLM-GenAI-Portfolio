"""Quick check that the models are ready before running the agents.

Run from the Lab-06-AI-Agents folder:  python src/check_setup.py
"""
import os

import config


def check_ollama():
    from langchain_ollama import ChatOllama
    try:
        reply = ChatOllama(model=config.OLLAMA_MODEL, temperature=0).invoke("Reply with the word OK.")
        print(f"Ollama ({config.OLLAMA_MODEL}): working -> {reply.content.strip()[:40]}")
    except Exception as e:
        print(f"Ollama ({config.OLLAMA_MODEL}): NOT working -> {e}")
        print("  Is Ollama running? Try:  ollama list   and   ollama pull llama3.2:3b")


def check_gemini():
    from dotenv import load_dotenv
    load_dotenv(config.BASE_DIR / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        print("Gemini: no GOOGLE_API_KEY in .env (only needed for the comparison runs)")
        return
    try:
        from google import genai
        client = genai.Client()
        flash = sorted(m.name.removeprefix("models/") for m in client.models.list()
                       if "flash" in m.name and "generateContent" in (m.supported_actions or []))
        print("Gemini Flash models this key can use:\n  " + "\n  ".join(flash))
        if config.GEMINI_MODEL not in flash:
            print(f"  NOTE: config.GEMINI_MODEL = '{config.GEMINI_MODEL}' is not in this list. "
                  "Change it in src/config.py.")
        reply = client.models.generate_content(model=config.GEMINI_MODEL,
                                               contents="Reply with the word OK.")
        print(f"Gemini ({config.GEMINI_MODEL}): working -> {reply.text.strip()[:40]}")
    except Exception as e:
        print(f"Gemini: NOT working -> {e}")


def check_rag():
    """Part C needs the Lab 05 Chroma database and its embedding model."""
    try:
        from tools.rag_tools import get_vectorstore, lab05, retrieve
        count = len(get_vectorstore().get()["ids"])
        if count == 0:
            print("RAG: the Lab 05 database is empty. Run  python src/ingest.py  in Lab-05-RAG-Pipeline")
            return
        top = retrieve("Faculty of Computing email address", k=1)[0]
        print(f"RAG (Lab 05 '{lab05.COLLECTION}', {lab05.EMBED_MODEL}): working -> {count} chunks, "
              f"test search hit page {top.metadata.get('page', 0) + 1}")
    except Exception as e:
        print(f"RAG: NOT working -> {e}")
        print("  Is qwen3-embedding:0.6b pulled in Ollama, and does Lab-05-RAG-Pipeline/chroma_db exist?")


def check_calendar():
    """Part D: signs in to Google (browser on the first run) and reads today's events."""
    from tools.calendar_tools import CREDENTIALS_FILE, get_calendar_events
    if not CREDENTIALS_FILE.exists():
        print("Google Calendar: credentials.json not found yet (needed for Part D)")
        return
    try:
        print(f"Google Calendar ({'primary' if config.CALENDAR_ID == 'primary' else 'test calendar from .env'}): working -> "
              + get_calendar_events.invoke({}).splitlines()[0])
    except Exception as e:
        print(f"Google Calendar: NOT working -> {e}")


if __name__ == "__main__":
    check_ollama()
    check_rag()
    check_calendar()
    check_gemini()
