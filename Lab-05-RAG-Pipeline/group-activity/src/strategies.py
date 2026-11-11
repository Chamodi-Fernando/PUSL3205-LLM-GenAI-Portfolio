"""Three chunking strategies compared by Group 2 (Context-Aware / Hierarchical RAG).

    1. FixedSize    - cut each page into fixed-size overlapping chunks (the lab's baseline)
    2. SectionBased - cut the document at its headings; long sections are split further,
                      and every chunk carries its section title
    3. ParentChild  - small "child" chunks are searched, but the whole "parent" section
                      they belong to is given to the LLM

All three use the SAME extracted text, so the only difference is how it is chunked.
Every strategy has the same interface, so evaluate.py works with all of them:
    strategy.label             -> short name used for result files and the ChromaDB collection
    strategy.build(rebuild)    -> index the PDFs, returns {"chunks", "avg_chars", "embedded"}
    strategy.retrieve(q)       -> list of {"text", "filename", "pages"} (pages = set of 1-based ints)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

# This file is in Lab-05-RAG-Pipeline/group-activity/src/. The shared settings (config.py)
# are in Lab-05-RAG-Pipeline/src/, so that folder is added to the import path.
LAB_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB_ROOT / "src"))

import pymupdf                                                    # noqa: E402
from langchain_core.documents import Document                    # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402
from langchain_ollama import OllamaEmbeddings                     # noqa: E402
from langchain_chroma import Chroma                               # noqa: E402

import config                                                     # noqa: E402

HEADING_EXTRA_SIZE = 2.5   # a line is a heading if its font is this much bigger than body text


# =====================================================================
# 1. Text extraction (shared by all strategies)
# =====================================================================
def extract_lines(pdf_path: Path, clean: bool) -> list[tuple[int, str, bool]]:
    """Read a PDF line by line -> [(page_number, text, is_heading), ...].

    Headings are detected from font size: the most common font size is the body text,
    and lines clearly bigger than that are headings.
    clean=True removes lines repeated on most pages (page headers/footers) and
    table-of-contents dot leaders ("........").
    """
    raw, size_chars = [], Counter()
    with pymupdf.open(pdf_path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = re.sub(r"\s+", " ", "".join(s["text"] for s in line["spans"])).strip()
                    size = max(s["size"] for s in spans)
                    raw.append((page_no, text, size))
                    for s in spans:
                        size_chars[round(s["size"], 1)] += len(s["text"].strip())
        n_pages = len(pdf)

    body_size = size_chars.most_common(1)[0][0] if size_chars else 11
    lines = [(p, t, size >= body_size + HEADING_EXTRA_SIZE and len(t) <= 150)
             for p, t, size in raw]

    if clean:
        # Lines that appear on at least half of the pages are headers/footers
        pages_per_line = Counter(t for _, t in {(p, t) for p, t, _ in lines})
        repeated = {t for t, n in pages_per_line.items() if n_pages >= 4 and n >= n_pages / 2}
        cleaned = []
        for p, t, is_h in lines:
            if t in repeated:
                continue
            t = re.sub(r"\s*\.{4,}\s*", " ", t).strip()   # "Title ........ 6" -> "Title 6"
            if t:
                cleaned.append((p, t, is_h))
        lines = cleaned
    return lines


def load_pdfs(clean: bool) -> list[tuple[str, list]]:
    """[(filename, lines), ...] for every PDF in data/pdfs."""
    pdfs = sorted(config.PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {config.PDF_DIR}")
    return [(pdf.name, extract_lines(pdf, clean)) for pdf in pdfs]


# =====================================================================
# 2. Sections (used by SectionBased and ParentChild)
# =====================================================================
def _clean_heading(text: str) -> str:
    return re.sub(r"[\s:*/]+$", "", text).strip()          # "Program Content: */**" -> "Program Content"


def split_into_sections(filename: str, lines) -> list[dict]:
    """Group lines into sections that start at each heading.

    A heading that repeats in the document (e.g. "Program Content" under every degree)
    is not unique, so it is prefixed with the last unique heading:
    "Bachelor of Science (Honours) in Computer Science > Program Content".
    Returns [{"title": str, "lines": [(page, text), ...]}, ...]
    """
    # Merge consecutive heading lines on the same page (long headings wrap onto 2 lines)
    items, i = [], 0
    while i < len(lines):
        page, text, is_heading = lines[i]
        if is_heading:
            parts, j = [text], i + 1
            while j < len(lines) and lines[j][2] and lines[j][0] == page:
                parts.append(lines[j][1])
                j += 1
            items.append(("heading", page, _clean_heading(" ".join(parts))))
            i = j
        else:
            items.append(("line", page, text))
            i += 1

    heading_counts = Counter(t.lower() for kind, _, t in items if kind == "heading")
    sections = []
    current = {"title": Path(filename).stem, "lines": []}   # text before the first heading
    last_unique = None
    for kind, page, text in items:
        if kind == "heading":
            if current["lines"]:
                sections.append(current)
            if heading_counts[text.lower()] > 1 and last_unique:
                title = f"{last_unique} > {text}"
            else:
                title = last_unique = text
            current = {"title": title, "lines": []}
        else:
            current["lines"].append((page, text))
    if current["lines"]:
        sections.append(current)
    return sections


def join_lines(lines) -> tuple[str, list[tuple[int, int, int]]]:
    """Join (page, text) lines into one string, remembering where each page's text sits."""
    text, spans = "", []
    for page, line in lines:
        spans.append((len(text), len(text) + len(line), page))
        text += line + "\n"
    return text, spans


def pages_between(spans, start: int, end: int) -> set[int]:
    """Pages whose text overlaps the character range [start, end)."""
    return {page for s, e, page in spans if s < end and e > start}


def split_with_pages(text: str, spans, splitter) -> list[tuple[str, set[int]]]:
    """Split text with a LangChain splitter and work out which page(s) each piece came from."""
    pieces = []
    for doc in splitter.create_documents([text]):
        start = doc.metadata.get("start_index", -1)
        if start < 0:                                     # position not found -> whole range
            pages = {p for _, _, p in spans}
        else:
            pages = pages_between(spans, start, start + len(doc.page_content))
        pieces.append((doc.page_content, pages))
    return pieces


# =====================================================================
# 3. Helpers for ChromaDB
# =====================================================================
def open_collection(name: str) -> Chroma:
    """A separate ChromaDB collection per strategy (the app's collection is not touched)."""
    return Chroma(collection_name=name,
                  embedding_function=OllamaEmbeddings(model=config.EMBED_MODEL),
                  persist_directory=str(config.DB_DIR))


def pages_to_str(pages) -> str:
    """ChromaDB metadata can't hold lists, so pages are stored as ',3,4,'."""
    return "," + ",".join(str(p) for p in sorted(pages)) + ","


def str_to_pages(text: str) -> set[int]:
    return {int(p) for p in text.strip(",").split(",") if p}


def format_pages(pages) -> str:
    """{5} -> 'page 5', {5, 6} -> 'pages 5-6', {5, 9} -> 'pages 5, 9'."""
    pages = sorted(pages)
    if not pages:
        return "page ?"
    if len(pages) == 1:
        return f"page {pages[0]}"
    if pages == list(range(pages[0], pages[-1] + 1)):
        return f"pages {pages[0]}-{pages[-1]}"
    return "pages " + ", ".join(map(str, pages))


class _Base:
    """Shared build logic: make documents -> embed them into this strategy's collection."""
    label = "base"

    def __init__(self, clean: bool = True):
        self.clean = clean
        self.collection = ("eval_" + self.label + ("_clean" if clean else ""))[:63]
        self.store = open_collection(self.collection)

    def make_documents(self) -> list[Document]:
        raise NotImplementedError

    def build(self, rebuild: bool = False) -> dict:
        embedded = False
        if rebuild:
            self.store.delete_collection()
            self.store = open_collection(self.collection)
        if not self.store.get(limit=1)["ids"]:            # empty -> chunk + embed
            docs = self.make_documents()
            self.store.add_documents(docs, ids=[f"{self.label}_{i}" for i in range(len(docs))])
            embedded = True
        texts = self.store.get(include=["documents"])["documents"]
        return {"chunks": len(texts), "avg_chars": mean(map(len, texts)), "embedded": embedded}

    def _results(self, docs) -> list[dict]:
        return [{"text": d.page_content, "filename": d.metadata["filename"],
                 "pages": str_to_pages(d.metadata["pages"])} for d in docs]


# =====================================================================
# Strategy 1: fixed-size chunking (baseline)
# =====================================================================
class FixedSize(_Base):
    """Cut every page into fixed-size overlapping chunks, ignoring the document structure."""

    def __init__(self, chunk_size=1000, chunk_overlap=250, k=4, clean=True):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                                       chunk_overlap=chunk_overlap)
        self.k = k
        self.label = f"fixed_{chunk_size}_{chunk_overlap}"
        super().__init__(clean)

    def make_documents(self):
        docs = []
        for filename, lines in load_pdfs(self.clean):
            for page in sorted({p for p, _, _ in lines}):
                page_text = "\n".join(t for p, t, _ in lines if p == page)
                for piece in self.splitter.split_text(page_text):
                    docs.append(Document(piece, metadata={"filename": filename,
                                                          "pages": pages_to_str([page])}))
        return docs

    def retrieve(self, question):
        return self._results(self.store.similarity_search(question, k=self.k))


# =====================================================================
# Strategy 2: section-based chunking
# =====================================================================
class SectionBased(_Base):
    """One chunk per section. Sections longer than chunk_size are split further,
    but chunks never cross a section boundary and each starts with its section title."""

    def __init__(self, chunk_size=1000, chunk_overlap=250, k=4, clean=True):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                                       chunk_overlap=chunk_overlap,
                                                       add_start_index=True)
        self.k = k
        self.label = f"section_{chunk_size}_{chunk_overlap}"
        super().__init__(clean)

    def make_documents(self):
        docs = []
        for filename, lines in load_pdfs(self.clean):
            for section in split_into_sections(filename, lines):
                text, spans = join_lines(section["lines"])
                for piece, pages in split_with_pages(text, spans, self.splitter):
                    docs.append(Document(
                        f"[Section: {section['title']}]\n{piece}",
                        metadata={"filename": filename, "pages": pages_to_str(pages),
                                  "section": section["title"]}))
        return docs

    def retrieve(self, question):
        return self._results(self.store.similarity_search(question, k=self.k))


# =====================================================================
# Strategy 3: parent-child retrieval
# =====================================================================
class ParentChild(_Base):
    """Small child chunks are embedded and searched (precise matching);
    the LLM receives their whole parent section (full context).
    Parents are kept in a JSON file next to the database; only children are embedded."""

    def __init__(self, child_size=400, child_overlap=50, parent_max=4000,
                 child_k=10, parent_k=3, clean=True):
        self.child_splitter = RecursiveCharacterTextSplitter(chunk_size=child_size,
                                                             chunk_overlap=child_overlap,
                                                             add_start_index=True)
        self.parent_splitter = RecursiveCharacterTextSplitter(chunk_size=parent_max,
                                                              chunk_overlap=0,
                                                              add_start_index=True)
        self.child_k, self.parent_k = child_k, parent_k
        self.label = f"parent_child_c{child_size}_{child_overlap}_p{parent_max}"
        super().__init__(clean)
        self.parents_file = config.DB_DIR / f"{self.collection}_parents.json"
        self.parents = (json.loads(self.parents_file.read_text(encoding="utf-8"))
                        if self.parents_file.exists() else {})

    def make_documents(self):
        children, self.parents = [], {}
        for filename, lines in load_pdfs(self.clean):
            for section in split_into_sections(filename, lines):
                text, spans = join_lines(section["lines"])
                # Very long sections become several parents (max parent_max characters)
                for parent_text, parent_pages in split_with_pages(text, spans, self.parent_splitter):
                    pid = f"p{len(self.parents)}"
                    self.parents[pid] = {"text": f"[Section: {section['title']}]\n{parent_text}",
                                         "filename": filename, "pages": sorted(parent_pages)}
                    # Children: small pieces of this parent - these are what get embedded
                    for child_text, _ in split_with_pages(parent_text, [], self.child_splitter):
                        children.append(Document(child_text, metadata={
                            "filename": filename, "parent_id": pid,
                            "pages": pages_to_str(parent_pages)}))
        config.DB_DIR.mkdir(exist_ok=True)
        self.parents_file.write_text(json.dumps(self.parents, indent=1), encoding="utf-8")
        return children

    def build(self, rebuild=False):
        if not self.parents:                 # parents file missing -> must rebuild everything
            rebuild = True
        stats = super().build(rebuild)
        stats["parents"] = len(self.parents)
        stats["avg_parent_chars"] = mean(len(p["text"]) for p in self.parents.values())
        return stats

    def retrieve(self, question):
        children = self.store.similarity_search(question, k=self.child_k)
        parent_ids = list(dict.fromkeys(c.metadata["parent_id"] for c in children))  # unique, in rank order
        results = []
        for pid in parent_ids[:self.parent_k]:
            p = self.parents[pid]
            results.append({"text": p["text"], "filename": p["filename"], "pages": set(p["pages"])})
        return results
