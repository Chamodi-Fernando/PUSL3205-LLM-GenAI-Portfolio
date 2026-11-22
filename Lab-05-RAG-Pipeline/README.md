# Lab 05: Retrieval-Augmented Generation (RAG) Pipeline

| | |
|---|---|
| **Laboratory session** | Lab 05, RAG architecture: a local university knowledge assistant |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | Ilekuttige Fernando (10967060) |
| **Date** | 31 October 2026 |
| **Type** | Individual, local Python application (no notebook), plus a group activity (Group 2, done individually) |
| **Environment** | Local Windows PC, VS Code, Python 3.13, Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`), LangChain, ChromaDB, Streamlit |
| **Code** | [`src/`](src/) |
| **Group activity** | [Context-Aware and Hierarchical RAG: chunking comparison](group-activity/README.md) |

---

## 1. Objective

A Large Language Model only knows what was in its training data, and when it does not know something it often
guesses. Retrieval-Augmented Generation (RAG) fixes this by giving the model the relevant parts of our own documents
at question time and asking it to answer only from them, like an open-book exam.

The aim of this lab was to build a RAG assistant for NSBM university documents that runs entirely on my own
computer, then extend it. The lab had three parts:

1. **Basic RAG pipeline:** load PDFs, split them into chunks, embed the chunks, store them in a vector database, and
   answer questions from the retrieved chunks with a local LLM.
2. **Chat window and task:** put the pipeline behind a Streamlit chat interface, then change it so it reads many PDFs
   and lets users upload their own PDFs and ask questions about them.
3. **Group activity:** improve one limitation of the basic system. I did Group 2 on my own: comparing fixed-size
   chunking, section-based chunking and parent-child retrieval. It is documented separately in
   [`group-activity/`](group-activity/README.md).

## 2. Tasks and Implementation

The pipeline has two stages. **Indexing** happens once per document: PDF → text per page → chunks → embeddings →
ChromaDB. **Question answering** happens for every question: question → embedding → the most similar chunks → prompt
with those chunks → Llama 3.2 → answer with sources.

### 2.1 Environment setup

I followed the lab sheet's setup with a few changes:

* **Python 3.13** instead of 3.12, because it was already installed and all the libraries support it.
* **Ollama** installed from ollama.com. Before downloading the models I set `OLLAMA_MODELS` to a folder on my D: drive
  to save space on C:. The two models are about 2.7 GB together.
* A virtual environment, `rag_env`, inside the lab folder.
* **A shorter library list.** I left out `sentence-transformers` (it pulls in PyTorch, and Ollama already creates the
  embeddings), `python-docx` (I only use PDFs) and `python-dotenv` (my settings are in `config.py`). For the optional
  reranker I used `fastembed`, which runs the model in ONNX format without PyTorch.

All settings (folders, model names, chunk size, top-k, reranker) are in [`src/config.py`](src/config.py), so every
script uses the same values.

### 2.2 Indexing the documents: `ingest.py`

[`src/ingest.py`](src/ingest.py) reads every PDF in `data/pdfs/` and adds it to ChromaDB:

1. **Load:** PyMuPDF reads the PDF page by page, keeping the page number.
2. **Split:** LangChain's `RecursiveCharacterTextSplitter` cuts each page into chunks of 1,000 characters with an
   overlap, so a sentence cut at a chunk boundary still appears whole in one of the chunks. I started with the lab's
   150-character overlap and later increased it to 250.
3. **Label:** every chunk stores its file name, page number and a SHA-256 fingerprint of the PDF.
4. **Embed and store:** `qwen3-embedding:0.6b` turns each chunk into a vector, and ChromaDB saves it in `chroma_db/`.

The fingerprint means the same PDF is never added twice: running the script again prints *Skipped (already indexed)*.
If a PDF fails halfway, its partly added chunks are removed. `python src/ingest.py --reset` rebuilds the database, which
is needed after changing the chunk settings.

### 2.3 Retrieval and generation: `rag_pipeline.py`

[`src/rag_pipeline.py`](src/rag_pipeline.py) answers a question in three steps:

1. **Retrieve:** ChromaDB returns the 4 chunks whose embeddings are closest to the question's embedding.
2. **Augment:** the chunks are numbered (`[Source 1]` to `[Source 4]`, with file name and page) and put into the prompt.
3. **Generate:** Llama 3.2 3B answers at temperature 0, so the same question always gives the same answer.

The prompt tells the model to answer only from the context, cite the sources it used, combine sources where relevant,
mention it if sources disagree, and reply exactly *"I couldn't find that in the provided documents."* when the answer is
not there. It also tells the model to ignore any instructions written inside the documents, which protects against
prompt injection once users can upload their own PDFs. Running the file directly gives a question-and-answer loop in
the terminal.

**Similarity measure.** ChromaDB uses L2 (Euclidean) distance by default. Ollama returns normalised embeddings, and for
vectors of length 1 the squared L2 distance equals 2 − 2 × cosine similarity, so the ranking is the same as with
cosine similarity.

### 2.4 Chat window: `app.py`

[`src/app.py`](src/app.py) is the Streamlit interface. It reuses `answer_question()` from `rag_pipeline.py`, so the
interface contains no RAG logic of its own. Instead of the plain layout from the lab sheet, I designed a cleaner chat
interface with the same features:

* a dark frame (top bar, sidebar and bottom chat bar, with the top and bottom bars the same height) around a light
  conversation area, with the NSBM logo and the app name in the top bar;
* a welcome screen with four example questions that can be clicked;
* user questions in dark bubbles on the right, answers in white bubbles on the left;
* under every answer, the number of sources and the response time, with the sources as numbered cards (file and page);
* a sidebar showing the number of documents and indexed chunks, the PDF upload area, the stored documents, a switch
  for the optional reranker, the models in use, and a button to clear the chat;
* the chat history kept in `st.session_state`, and errors (for example Ollama not running) shown as a message
  instead of crashing the app.

All colours are set with CSS inside `app.py`, so the app looks the same whether Streamlit or the browser is in light
or dark mode. The logo is read from `assets/nsbm-logo.png`; if the file is missing, a plain "N" tile is shown instead.

### 2.5 Task: many PDFs and user uploads

The lab task was to make the app read more PDFs and let users upload their own:

* **Many PDFs:** `ingest.py` indexes every PDF in `data/pdfs/`, and each answer cites which file and page it used, so
  answers can combine documents.
* **Uploads:** the sidebar accepts several PDFs at once. For each file, `ingest_uploaded()` checks that it really is a
  PDF (it must start with `%PDF-`), skips it if the same file is already indexed, cleans the file name, saves it to
  `data/pdfs/` and indexes it. If indexing fails, the saved file is deleted. A progress bar and a message per file
  (indexed, already indexed or failed) show what happened, and the document list and chunk count update straight away.

I compared my version with the lecturer's sample code and kept its good ideas: the fingerprint check, the clean-up on
failure, and the prompt rules for citations and prompt injection.

### 2.6 Optional reranking

The lecturer's sample code reranked the retrieved chunks with a cross-encoder. A normal vector search embeds the
question and each chunk separately, which is fast but rough; a cross-encoder reads the question and a chunk together
and scores how well the chunk answers it. I added this as an option: with the switch on, the pipeline fetches 10
candidates (`RETRIEVE_K`) and the cross-encoder keeps the best 4. I used the ONNX version of
`ms-marco-MiniLM-L-6-v2` through FastEmbed, which needs no PyTorch; the model (about 80 MB) is downloaded into
`models/` on first use. Reranking is off by default, and the group activity was run without it so that it measures
chunking alone.

### 2.7 How to run

From the `Lab-05-RAG-Pipeline` folder in PowerShell:

```powershell
# one-time setup
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
py -3.13 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt

# every time (with Ollama running)
.\rag_env\Scripts\Activate.ps1
python src/ingest.py              # index the PDFs in data/pdfs/ (add --reset to rebuild)
python src/rag_pipeline.py        # optional: ask questions in the terminal
streamlit run src/app.py          # chat app at http://localhost:8501
```

The handbook PDF in `data/pdfs/` is committed so the database can be rebuilt. The database, the downloaded reranker
and the virtual environment (`chroma_db/`, `models/`, `rag_env/`) are not committed, because they are generated
files that `ingest.py` and `pip` recreate.

### 2.8 Folder structure

```
Lab-05-RAG-Pipeline/
├── README.md               this report
├── requirements.txt        Python libraries for this lab (Ollama is installed separately)
├── .streamlit/config.toml  base theme for the chat app
├── assets/                 NSBM logo shown in the app (nsbm-logo.png)
├── src/                    the RAG application
│   ├── config.py           shared settings
│   ├── ingest.py           PDFs -> chunks -> embeddings -> ChromaDB
│   ├── rag_pipeline.py     retrieve -> prompt -> Llama answer (terminal mode)
│   └── app.py              Streamlit chat app with PDF upload
├── screenshots/            evidence of the app working
├── group-activity/         Group 2: chunking comparison (own README)
├── data/pdfs/              NSBM PDFs (the handbook)
└── chroma_db/, models/, rag_env/   created locally (not committed)
```

## 3. Results and Evidence

**Models.** Both models were available in Ollama: `llama3.2:3b` (2.0 GB) and `qwen3-embedding:0.6b` (639 MB).

![Models in Ollama](screenshots/01_ollama_models.png)

*Screenshot 1. `ollama list` showing the LLM and the embedding model.*

**Without RAG.** Before building the pipeline, I asked Llama 3.2 directly *"In one sentence, what is RAG in AI?"*. It
answered that *"RAG stands for Randomized Autoencoder, a type of generative model in AI that uses an autoencoder
architecture..."*. This is wrong: RAG stands for Retrieval-Augmented Generation. The model gave a confident, fluent
and completely made-up answer (a hallucination), which is exactly what RAG is meant to prevent.

![Llama without RAG](screenshots/02_no_rag_answer.png)

*Screenshot 2. Llama 3.2 answering from memory, without retrieved documents.*

**Indexing.** The first indexing run, with 1,000-character chunks and a 150-character overlap, turned the 20-page
Computing Awards Handbook into 39 chunks in 35 seconds. With the final 250-character overlap the handbook gives
43 chunks, as shown in the app's sidebar.

**Chat app.** Screenshot 3 shows the app's start page: the top bar with the NSBM logo, the welcome text with four
example questions, the sidebar with the knowledge base (1 document, 43 chunks), and the chat bar at the bottom.

![App start page](screenshots/06_rag_app_main_page.png)

*Screenshot 3. The start page of the chat app.*

When I asked *"What is the email address of the computing faculty?"*, the app answered *soc@nsbm.lk*, which is
correct, in 4.2 seconds (Screenshot 4). The first source is page 1 of the handbook, where the contact details are
printed, so the answer can be checked against the document.

![Chat answer with sources](screenshots/03_chat_answer.png)

*Screenshot 4. An answer in the chat app, with its numbered sources and response time.*

The sidebar holds the upload area for adding PDFs (Screenshot 5). After choosing one or more files and clicking
**Process documents**, each file is checked, saved and indexed, and the document list and chunk count update.

![Upload area](screenshots/04_upload_pdfs.png)

*Screenshot 5. The knowledge base summary and the PDF upload area in the sidebar.*

When I asked about tuition fees, which the handbook does not cover, the app replied *"I couldn't find that in the
provided documents."* instead of guessing (Screenshot 6). The four retrieved chunks are still listed under the answer,
which shows that the model received context but correctly decided it did not contain the answer.

![Refusal](screenshots/05_refusal.png)

*Screenshot 6. A question outside the documents is refused instead of answered from memory.*

**Measured quality.** The group activity measured this same fixed-size method on 32 questions about the handbook. It
answered 19 of 28 answerable questions correctly and refused all 4 questions that the handbook cannot answer. Simple
facts were always right; most mistakes were in module tables (for example calling an elective module *Core*) or in
questions whose answer sits in a part of the handbook that retrieval did not reach. With the model
already loaded, generating an answer took about 1.7 seconds on average, plus about 85 ms for retrieval.

## 4. Observations

* **RAG grounds the answers.** Without documents, Llama confidently made up what RAG stands for. With documents, it
  answered from the handbook, cited its sources and refused questions that the documents could not answer.
* **Answers are good but not always right.** Some answers were accurate and some were wrong or incomplete. Two causes
  stood out. Retrieval sometimes returned the wrong part of the handbook: when I asked which degree programmes the
  faculty offers, the app listed only two of the five, because all the retrieved chunks came from page 2 (the faculty
  introduction) and none from pages 4 and 5, where the full list is. Also, a 1,000-character chunk of a module table
  often does not contain the programme name, so the small 3B model can misread the table even when it has the right
  page. This led directly to my group activity on chunking.
* **Local models are practical, but the first answer is slow.** Everything ran offline on my PC, and the whole setup
  (two models and the environment) needed only a few gigabytes. With the model already in memory an answer took about
  2 seconds, but the first question after starting took over 30 seconds because Ollama had to load the models, and some
  later answers in the app took around 10 seconds.

**Challenges.**
* After installing Ollama, PowerShell inside VS Code did not recognise the `ollama` command. VS Code had been open
  during the installation and still had the old `PATH`; restarting VS Code fixed it.
* Installing ChromaDB pulled in many extra packages (for example the Kubernetes client and ONNX Runtime) because it
  can also run as a server. They are not used here but take space in `rag_env`.
* LangChain shows a deprecation warning for `langchain-community`, which provides the PDF loader. It still works;
  in the long term the loader could be replaced by calling PyMuPDF directly.
* The lab sheet's reranker needed PyTorch through `sentence-transformers`. I avoided that large download by running
  the same kind of model in ONNX format with FastEmbed.
* After changing the chunk overlap, the database had to be rebuilt with `--reset`, because the duplicate check skips
  files that are already indexed.

## 5. Learning Outcomes

### Summary

I built a complete RAG assistant that runs locally: PyMuPDF and LangChain to load and chunk PDFs, Qwen3-Embedding and
ChromaDB to store and search them, Llama 3.2 3B through Ollama to answer, and a Streamlit chat app that shows its
sources and accepts new PDFs. It answered most handbook questions correctly with page-level sources and refused
questions outside the documents. Its main weakness is structured content such as module tables, which I investigated
in the group activity.

### What I learned

* How the RAG steps fit together, and that each one (chunk size, overlap, top-k, the prompt) changes the answers.
* What embeddings and a vector database actually do: similar meanings become nearby vectors, and retrieval is a
  nearest-neighbour search.
* That the prompt matters as much as the retrieval. Telling the model to answer only from the context, cite sources
  and refuse when unsure turned a guessing model into a grounded one.
* That a RAG app that accepts uploads needs checks: valid file type, duplicate detection, clean-up on failure, and
  protection against instructions hidden inside documents.
* How to work with local models: installing Ollama, managing disk space, and choosing lighter libraries (ONNX instead
  of PyTorch) when they do the same job.

## Group activity

For the group activity I compared fixed-size chunking (this app's method), section-based chunking and parent-child
retrieval on the same handbook, with 32 evaluation questions. Section-based chunking retrieved the right page for every
answerable question and ranked it first far more often (MRR 0.94 against 0.74), while answer accuracy was the same for
both (19 of 28). Parent-child retrieval came last. The full report, dataset, code and results are in
[`group-activity/`](group-activity/README.md).

## References

1. Lewis, P., Perez, E., Piktus, A. et al. (2020) 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', *Advances in Neural Information Processing Systems*, 33, pp. 9459–9474.
2. LangChain (2026) *LangChain documentation*. Available at: https://python.langchain.com
3. Chroma (2026) *Chroma documentation*. Available at: https://docs.trychroma.com
4. Ollama (2026) *Ollama documentation*. Available at: https://docs.ollama.com
5. Streamlit (2026) *Streamlit documentation*. Available at: https://docs.streamlit.io
6. Artifex (2026) *PyMuPDF documentation*. Available at: https://pymupdf.readthedocs.io
7. Qdrant (2026) *FastEmbed documentation*. Available at: https://qdrant.github.io/fastembed/
8. Zhang, Y. et al. (2025) 'Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models', *arXiv:2506.05176*.
9. Meta AI (2024) *Llama 3.2: Revolutionizing edge AI and vision with open, customizable models*.
