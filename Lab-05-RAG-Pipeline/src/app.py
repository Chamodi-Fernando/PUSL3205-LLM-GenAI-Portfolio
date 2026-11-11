"""Streamlit chat app for the NSBM University Assistant (Lab 05).

Run from the Lab-05-RAG-Pipeline folder, with rag_env active and Ollama running:
    streamlit run src/app.py

Features: chat with the indexed NSBM PDFs, numbered sources with page numbers,
upload of extra PDFs (several at once), optional cross-encoder reranking, and
response times. The RAG logic itself lives in ingest.py and rag_pipeline.py;
this file is only the user interface.

Logo: the app shows assets/nsbm-logo.png (or .jpg / .svg) if that file exists,
otherwise a plain "N" tile.
"""
import base64
import html
import time

import streamlit as st

import config
from ingest import get_vectorstore, ingest_uploaded, list_documents
from rag_pipeline import answer_question

st.set_page_config(page_title="NSBM University Assistant", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

# Example questions shown on the welcome screen (all answerable from the computing handbook)
SUGGESTIONS = [
    "Which degree programmes does the Faculty of Computing offer?",
    "Is Artificial Intelligence core or elective in BSc (Hons) Computer Science?",
    "How long is the internship in the BSc in Multimedia?",
    "What career prospects are listed for Computer Networks graduates?",
]

BAR_HEIGHT = 64          # the top bar and the bottom chat bar have the same height (px)


def load_logo() -> str | None:
    """Return the logo as a data URI so it can be used inside HTML and CSS."""
    types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml"}
    for ext, mime in types.items():
        path = config.BASE_DIR / "assets" / f"nsbm-logo{ext}"
        if path.exists():
            return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return None


LOGO = load_logo()
# The brand mark in the top bar: the logo on a white tile, or an "N" tile if there is no logo file
if LOGO:
    BRAND_ICON = f"background: #fff url('{LOGO}') no-repeat center / 78%;"
    BRAND_TEXT = ""
else:
    BRAND_ICON = "background: #14794f;"
    BRAND_TEXT = "N"

# ---------------------------------------------------------------------
# Styling. I set every colour here instead of relying on Streamlit's theme,
# so the app looks the same in light and dark mode. Layout: a dark frame
# (top bar, sidebar, bottom chat bar) around a light conversation area.
# ---------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Inter:wght@400;500;600&display=swap');

:root {{
  --frame: #17201d; --frame-2: #222d29; --frame-line: #2f3b37; --frame-ink: #eef1ee; --frame-ink-2: #9aa7a2;
  --paper: #f6f5f0; --card: #ffffff; --line: #e2e0d8; --ink: #1b2220; --ink-2: #5c6662;
  --accent: #1a8a5a; --accent-dark: #14794f; --accent-soft: #e3f1e9;
  --bar: {BAR_HEIGHT}px;
}}
html, body, .stApp, .stMarkdown, textarea, input, button {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: var(--paper); color: var(--ink); }}
.stApp .stMarkdown p, .stApp .stMarkdown li {{ color: var(--ink); }}

/* ---------- top bar ---------- */
header[data-testid="stHeader"] {{ background: var(--frame); height: var(--bar); border-bottom: 1px solid var(--frame-line); }}
header[data-testid="stHeader"]::before {{
  content: "{BRAND_TEXT}"; position: absolute; left: 24px; top: calc((var(--bar) - 36px) / 2);
  width: 36px; height: 36px; border-radius: 9px; {BRAND_ICON}
  color: #fff; font: 600 18px/36px 'Fraunces', Georgia, serif; text-align: center; }}
header[data-testid="stHeader"]::after {{
  content: "NSBM University Assistant"; position: absolute; left: 72px; top: 0; line-height: var(--bar);
  color: var(--frame-ink); font: 600 1.08rem/var(--bar) 'Fraunces', Georgia, serif; letter-spacing: .2px; }}
header[data-testid="stHeader"] * {{ color: var(--frame-ink) !important; }}
[data-testid="stToolbar"] {{ top: calc((var(--bar) - 40px) / 2); }}
[data-testid="stAppDeployButton"] {{ display: none; }}

/* ---------- main area ---------- */
.block-container {{ max-width: 820px; padding-top: calc(var(--bar) + 28px); padding-bottom: calc(var(--bar) + 24px); }}

.hero {{ text-align: center; margin: 7vh 0 22px; }}
.hero h1 {{ font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: 1.9rem; color: var(--ink); margin: 0 0 8px; padding: 0; }}
.hero p {{ color: var(--ink-2) !important; font-size: .95rem; margin: 0 auto; max-width: 520px; line-height: 1.55; }}

/* suggestion buttons (main area) */
.block-container div[data-testid="stButton"] button {{
  background: var(--card); color: var(--ink); border: 1px solid var(--line); border-radius: 14px;
  min-height: 3.4rem; padding: 10px 14px; box-shadow: 0 1px 2px rgba(0,0,0,.03); }}
.block-container div[data-testid="stButton"] button p {{ white-space: normal; text-align: left; line-height: 1.35; font-size: .88rem; color: var(--ink); }}
.block-container div[data-testid="stButton"] button:hover {{ border-color: var(--accent); }}
.block-container div[data-testid="stButton"] button:hover p {{ color: var(--accent-dark); }}

/* chat bubbles: each message carries a hidden marker (.msg-user / .msg-bot) so CSS can tell them apart */
[data-testid="stElementContainer"]:has(.msg-user), [data-testid="stElementContainer"]:has(.msg-bot) {{ display: none; }}
[data-testid="stChatMessage"] {{ background: var(--card); border: 1px solid var(--line); border-radius: 18px;
  padding: 14px 18px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,.03); }}
[data-testid="stChatMessage"]:has(.msg-user) {{ background: var(--frame); border-color: var(--frame);
  margin-left: 16%; width: 84%; flex-direction: row-reverse; }}
[data-testid="stChatMessage"]:has(.msg-user) p {{ color: var(--frame-ink) !important; text-align: right; }}
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stChatMessageAvatarCustom"] {{ background: var(--frame-2); color: var(--frame-ink); border: none; }}
[data-testid="stChatMessage"]:has(.msg-bot) [data-testid="stChatMessageAvatarCustom"] {{ background: var(--accent); color: #fff; border: none; }}

/* sources under an answer */
.meta {{ color: var(--ink-2); font-size: .78rem; margin-top: 4px; }}
.meta b {{ color: var(--accent-dark); font-weight: 600; }}
.block-container [data-testid="stExpander"] details {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; }}
.block-container [data-testid="stExpander"] summary {{ background: var(--paper) !important; border-radius: 12px; }}
.block-container [data-testid="stExpander"] summary:hover {{ background: var(--accent-soft) !important; }}
.block-container [data-testid="stExpander"] summary p, .block-container [data-testid="stExpander"] summary svg {{ color: var(--ink-2) !important; font-size: .82rem; }}
.src-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 8px; }}
.src-card {{ border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; background: var(--paper); font-size: .8rem; }}
.src-num {{ display: inline-block; min-width: 20px; padding: 0 6px; border-radius: 999px; background: var(--accent-soft);
  color: var(--accent-dark); font-weight: 600; font-size: .72rem; text-align: center; margin-right: 6px; }}
.src-name {{ color: var(--ink); font-weight: 500; overflow-wrap: anywhere; }}
.src-page {{ color: var(--ink-2); display: block; margin-top: 2px; }}

/* ---------- bottom chat bar (same height as the top bar) ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div {{ background: var(--frame) !important; }}
[data-testid="stBottom"] > div {{ height: var(--bar); box-shadow: inset 0 1px 0 var(--frame-line); }}
[data-testid="stBottomBlockContainer"] {{ max-width: 820px; height: 100%; padding: 0 1rem !important;
  display: flex; flex-direction: column; justify-content: center; }}
[data-testid="stChatInput"] {{ background: var(--frame-2) !important; border: 1px solid var(--frame-line) !important; border-radius: 12px; }}
[data-testid="stChatInput"] > div {{ background: var(--frame-2) !important; padding: 4px 8px 4px 14px !important; min-height: 0 !important; }}
[data-testid="stChatInput"] textarea {{ color: var(--frame-ink) !important; background: transparent !important; caret-color: var(--frame-ink); }}
[data-testid="stChatInput"] textarea::placeholder {{ color: var(--frame-ink-2) !important; }}
[data-testid="stChatInput"] button {{ background: var(--accent) !important; color: #fff !important; border-radius: 9px; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: var(--frame); border-right: 1px solid var(--frame-line); }}
section[data-testid="stSidebar"] > div {{ background: var(--frame); }}
[data-testid="stSidebarHeader"] {{ height: var(--bar); border-bottom: 1px solid var(--frame-line); padding-top: 0; padding-bottom: 0; align-items: center; }}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small, section[data-testid="stSidebar"] svg {{ color: var(--frame-ink); fill: currentColor; }}
section[data-testid="stSidebar"] hr {{ border-color: var(--frame-line); margin: 14px 0; }}
.side-label {{ font-size: .7rem; letter-spacing: .09em; text-transform: uppercase; color: var(--frame-ink-2); margin: 18px 0 8px; font-weight: 600; }}
.stats {{ display: flex; gap: 18px; color: var(--frame-ink-2); font-size: .82rem; }}
.stats b {{ color: var(--frame-ink); font-size: 1.15rem; font-weight: 600; margin-right: 4px; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background: var(--frame-2); border: 1px dashed var(--frame-line); border-radius: 12px; padding: 12px; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] * {{ color: var(--frame-ink-2) !important; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{ background: transparent; border: 1px solid var(--frame-line); color: var(--frame-ink); border-radius: 9px; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {{ color: var(--frame-ink) !important; }}
section[data-testid="stSidebar"] div[data-testid="stButton"] button {{ border-radius: 10px; min-height: 2.5rem; }}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {{ background: var(--accent); border: 1px solid var(--accent); }}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"]:hover {{ background: var(--accent-dark); }}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"] {{ background: transparent; border: 1px solid var(--frame-line); }}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"]:hover {{ border-color: var(--frame-ink-2); }}
.doc {{ display: flex; gap: 8px; align-items: baseline; font-size: .8rem; color: var(--frame-ink); padding: 7px 0;
  border-bottom: 1px solid var(--frame-line); overflow-wrap: anywhere; line-height: 1.35; }}
.doc:last-child {{ border-bottom: none; }}
/* reranker switch: visible track on the dark sidebar, green when on */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label > div:not([data-testid]) {{ background: var(--frame-line) !important; }}
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label:has(input:checked) > div:not([data-testid]) {{ background: var(--accent) !important; }}
.doc .dot {{ width: 6px; height: 6px; border-radius: 50%; background: var(--accent); flex: none; transform: translateY(-1px); }}
.empty {{ color: var(--frame-ink-2); font-size: .8rem; }}
.model {{ font-size: .74rem; color: var(--frame-ink-2); line-height: 1.7; }}
.model code {{ background: var(--frame-2); color: var(--frame-ink); font-size: .72rem; padding: 1px 5px; border-radius: 5px; }}
section[data-testid="stSidebar"] [data-testid="stAlert"] {{ border-radius: 10px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def count_chunks(version: int) -> int | None:
    """Number of chunks stored in ChromaDB. `version` changes after an upload,
    which tells Streamlit's cache to count again."""
    try:
        return len(get_vectorstore().get(include=[])["ids"])
    except Exception:
        return None


def render_sources(sources, seconds, reranked):
    """Show response time and the numbered source cards under an answer."""
    if not sources:
        return
    parts = [f"<b>{len(sources)}</b> sources"]
    if seconds is not None:
        parts.append(f"<b>{seconds:.1f}s</b>")
    if reranked:
        parts.append("reranked")
    st.markdown(f'<div class="meta">{" · ".join(parts)}</div>', unsafe_allow_html=True)

    cards = []
    for s in sources:
        score = f" · relevance {s['score']:.2f}" if s.get("score") is not None else ""
        cards.append(
            f'<div class="src-card"><span class="src-num">{s["n"]}</span>'
            f'<span class="src-name">{html.escape(str(s["document"]))}</span>'
            f'<span class="src-page">page {s["page"]}{score}</span></div>')
    with st.expander("View sources"):
        st.markdown(f'<div class="src-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


# Session state survives Streamlit's reruns
st.session_state.setdefault("messages", [])
st.session_state.setdefault("db_version", 0)
st.session_state.setdefault("use_reranker", config.USE_RERANKER)


# ---------------------------------------------------------------------
# Sidebar: knowledge base, upload, settings
# ---------------------------------------------------------------------
with st.sidebar:
    docs = list_documents()
    chunks = count_chunks(st.session_state.db_version)

    st.markdown('<div class="side-label">Knowledge base</div>', unsafe_allow_html=True)
    plural = lambda n, word: word if n == 1 else word + "s"
    st.markdown(f'<div class="stats"><span><b>{len(docs)}</b>{plural(len(docs), "document")}</span>'
                f'<span><b>{chunks if chunks is not None else "?"}</b>{plural(chunks or 0, "chunk")}</span></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="side-label">Add documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader("Add PDF documents", type=["pdf"], accept_multiple_files=True,
                                      label_visibility="collapsed")
    if st.button("Process documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please choose PDF files first.")
        else:
            progress = st.progress(0.0)
            for i, f in enumerate(uploaded_files, start=1):
                try:
                    with st.spinner(f"Processing {f.name}..."):
                        message = ingest_uploaded(f)
                    (st.info if message.startswith("Already") else st.success)(message)
                except Exception as e:
                    st.error(f"Failed: {f.name} - {e}")
                progress.progress(i / len(uploaded_files))
            st.session_state.db_version += 1          # refresh the chunk count
            docs = list_documents()

    st.markdown('<div class="side-label">Stored documents</div>', unsafe_allow_html=True)
    if docs:
        st.markdown("".join(f'<div class="doc"><span class="dot"></span><span>{html.escape(p.name)}</span></div>'
                            for p in docs), unsafe_allow_html=True)
    else:
        st.markdown('<div class="empty">No PDFs stored yet.</div>', unsafe_allow_html=True)

    st.divider()
    st.toggle("Rerank results", key="use_reranker",
              help=f"Fetch {config.RETRIEVE_K} chunks with vector search, rerank them with a "
                   f"cross-encoder and keep the best {config.TOP_K}.")
    st.markdown(
        f'<div class="model">LLM <code>{config.LLM_MODEL}</code><br>'
        f'Embeddings <code>{config.EMBED_MODEL}</code><br>'
        f'Chunks {config.CHUNK_SIZE} chars · overlap {config.CHUNK_OVERLAP} · top {config.TOP_K}</div>',
        unsafe_allow_html=True)
    st.write("")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------
# Main area. I read the new question first (typed or a clicked suggestion),
# so the welcome screen disappears in the same run that the question is asked.
# ---------------------------------------------------------------------
question = st.chat_input("Ask a question about the university...")
if not question:
    question = st.session_state.pop("pending_question", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})

if not st.session_state.messages:
    st.markdown(
        '<div class="hero"><h1>What would you like to know?</h1>'
        '<p>Ask about programmes, modules and regulations. I answer only from the indexed NSBM '
        'documents, show the pages I used, and say so when the answer is not there.</p></div>',
        unsafe_allow_html=True)
    cols = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        if cols[i % 2].button(suggestion, key=f"suggest_{i}", use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}
MARKERS = {"user": '<span class="msg-user"></span>', "assistant": '<span class="msg-bot"></span>'}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(MARKERS[msg["role"]], unsafe_allow_html=True)
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources"), msg.get("seconds"), msg.get("reranked"))

if question:
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        st.markdown(MARKERS["assistant"], unsafe_allow_html=True)
        try:
            with st.spinner("Searching the documents..."):
                start = time.time()
                result = answer_question(question, use_reranker=st.session_state.use_reranker)
                seconds = time.time() - start
            st.markdown(result["answer"])
            render_sources(result["sources"], seconds, result.get("reranked"))
            st.session_state.messages.append({
                "role": "assistant", "content": result["answer"], "sources": result["sources"],
                "seconds": seconds, "reranked": result.get("reranked"),
            })
        except Exception as e:
            st.error(f"Error: {e}  (Is Ollama running?)")
