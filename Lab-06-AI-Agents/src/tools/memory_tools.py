"""Part B: long-term memory stored in SQLite, and the Memory Search tool.

How the memory works:
  - After each turn, what the user said is saved as a row in the 'memories' table,
    unless it is only a question (questions are not facts about the user).
  - The agent gets one tool, memory_search, to look those rows up by keyword.
  - Because the rows are in a file (memory.db), they are still there after the
    program is closed and opened again. A normal chat history is lost at that point.
"""
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

# Common words that do not help a keyword search
STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "i", "me", "my", "mine",
    "you", "your", "what", "whats", "which", "who", "where", "when", "how", "why", "do",
    "does", "did", "of", "in", "on", "at", "to", "for", "and", "or", "it", "that", "this",
    "tell", "about", "know", "remember", "user", "users", "please", "can", "could",
}


class MemoryStore:
    """A small wrapper around one SQLite file."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS memories (
                               id         INTEGER PRIMARY KEY AUTOINCREMENT,
                               content    TEXT NOT NULL,
                               created_at TEXT NOT NULL)""")

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def save(self, text: str) -> bool:
        """Save a user message. Returns False when it was skipped."""
        text = text.strip()
        if not text or text.endswith("?"):            # a pure question holds no new fact
            return False
        with self._connect() as con:
            con.execute("INSERT INTO memories (content, created_at) VALUES (?, ?)",
                        (text, datetime.now().isoformat(timespec="seconds")))
        return True

    def all(self) -> list[tuple]:
        with self._connect() as con:
            return con.execute("SELECT id, content, created_at FROM memories ORDER BY id").fetchall()

    def search(self, query: str, limit: int = 5) -> list[tuple]:
        """Rank stored memories by how many of the query's keywords they contain."""
        keywords = keywords_of(query)
        rows = self.all()
        scored = []
        for row in rows:
            words = set(keywords_of(row[1], keep_all=True))
            score = sum(1 for k in keywords if k in words)
            if score:
                scored.append((score, row))
        scored.sort(key=lambda x: (x[0], x[1][0]), reverse=True)   # best match, then newest
        return [row for _, row in scored[:limit]]


def keywords_of(text: str, keep_all: bool = False) -> list[str]:
    """Lower-case words with a simple plural/hyphen clean-up, e.g. 'third-year' -> 'third', 'year'."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not keep_all:
        words = [w for w in words if w not in STOPWORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


def make_memory_search_tool(store: MemoryStore):
    """Create the memory_search tool for a given SQLite file."""

    @tool(parse_docstring=True)
    def memory_search(query: str) -> str:
        """Search the long-term memory of what the user has told you in earlier conversations (their name, where they live, studies, likes and other personal facts). Call this whenever the user asks about themselves or about something they told you before.

        Args:
            query: A few keywords about what to look for, for example "name" or "favourite language".
        """
        found = store.search(query)
        if found:
            lines = [f"- \"{content}\" (saved {created[:16].replace('T', ' ')})"
                     for _, content, created in found]
            return "Memories that match:\n" + "\n".join(lines)
        recent = store.all()[-5:]
        if not recent:
            return "The memory is empty. The user has not told you anything yet."
        lines = [f"- \"{content}\"" for _, content, _ in recent]
        return ("No memory matches those keywords. The most recent things the user said were:\n"
                + "\n".join(lines))

    return memory_search
