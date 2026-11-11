# Lab 05 Group Activity: Context-Aware and Hierarchical RAG (Group 2)

| | |
|---|---|
| **Laboratory session** | Lab 05, RAG pipeline. Group activity: *From Naive RAG to Intelligent University Knowledge Retrieval* |
| **Topic** | Group 2, Context-Aware / Hierarchical RAG: compare fixed-size chunking, section-based chunking and parent-child retrieval, and find which works best for long academic handbooks |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | ICKS Fernando |
| **Date** | 31 October 2026 |
| **Type** | Group activity, done individually; local Python experiment with an analysis notebook |
| **Environment** | Local Windows PC, Python 3.13, Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`), LangChain, ChromaDB |
| **Main lab** | [Lab 05 README](../README.md) (the basic RAG pipeline and chat app this experiment builds on) |

---

## Deliverables

The lab sheet lists seven deliverables for the group activity. This is where each one is:

| Deliverable | Where |
|---|---|
| Proposed architecture diagram | [`architecture/architecture.png`](architecture/architecture.png) (Mermaid source: [`architecture.mmd`](architecture/architecture.mmd)), explained in [section 2.1](#21-proposed-architecture) |
| Source code and setup instructions | [`src/strategies.py`](src/strategies.py) (the three strategies), [`src/evaluate.py`](src/evaluate.py) (the experiment); setup in [section 2.6](#26-setup-and-how-to-run) |
| Evaluation dataset (questions, reference answers, supporting documents) | [`evaluation-dataset/`](evaluation-dataset/README.md): the 32 questions with reference answers, and the handbook PDF they are answered from |
| Experimental results comparing baseline and proposed approaches | [`results/`](results/) (per-question CSVs, summaries, figures) and the analysis notebook [`notebooks/chunking-comparison.ipynb`](notebooks/chunking-comparison.ipynb) |
| Technical report: methodology, findings, limitations | this README |
| Working enhanced RAG application | the three retrieval pipelines in `src/strategies.py`, each run end to end (retrieval, prompt, Llama answer) by `src/evaluate.py` with the same prompt and LLM as the Lab 05 app. Because I did this activity on my own, I focused on the experiment and kept the chat app itself on fixed-size chunking |
| Live demonstration | the chat app from the main lab, which can be demonstrated live (screenshots in the [main lab README](../README.md#3-results-and-evidence)) |

## 1. Objective

The Lab 05 assistant uses **fixed-size chunking**: every page is cut into 1,000-character pieces without looking at
the document's structure. Academic handbooks are a hard case for this. The same module appears in several degree
programmes with different rules (for example, *Artificial Intelligence* is **core** in Computer Science but an
**elective** in Software Engineering), and the module tables run over two pages, so a 1,000-character piece of a
table usually does not contain the name of the programme it belongs to.

My aim was to find out whether respecting the document's structure improves the assistant, and which
structure-aware method works best. I compared three strategies on the same handbook and the same questions:

* **A. Fixed-size chunking** (baseline): the Lab 05 method.
* **B. Section-based chunking**: cut the document at its headings and label every chunk with its section title.
* **C. Parent-child retrieval**: search small "child" chunks, but give the LLM the whole "parent" section they come from.

## 2. Tasks and Implementation

### 2.1 Proposed architecture

![Architecture of the evaluated system](architecture/architecture.png)

*Figure 1. Architecture of the experiment. Text extraction, the embedding model, ChromaDB, the prompt and the LLM
are shared by all three strategies; only the chunking and retrieval step (A, B, C) changes. Each strategy has its own
ChromaDB collection, so the chat app's database is not touched.*

### 2.2 The three strategies

| | A. Fixed-size (baseline) | B. Section-based | C. Parent-child |
|---|---|---|---|
| **How I cut the text** | each page into 1,000-character chunks, 250-character overlap | at the headings; sections longer than 1,000 characters split further, never across a section boundary | parents = whole sections (up to 4,000 characters); children = 400-character pieces (50 overlap) of a parent |
| **Context added** | none | every chunk starts with `[Section: <title>]` | the parent starts with `[Section: <title>]` |
| **What is embedded and searched** | the chunks | the chunks, title included | only the children |
| **What the LLM receives** | top 4 chunks | top 4 chunks | top 10 children mapped to their parents; the top 3 unique parents |
| **Units stored for this handbook** | 34 chunks (about 790 characters) | 32 chunks (about 910 characters) | 72 children, 14 parents (about 1,700 characters) |

**Finding the sections.** PyMuPDF reports the font size of every line. I take the most common size as body text
(11 pt in this handbook) and treat any line at least 2.5 pt larger as a heading (the handbook's titles are 16 pt).
Some headings repeat, such as *Program Content* under every degree, so I prefix a repeated heading with the last
unique heading. This gives section titles like *Bachelor of Science (Honours) in Computer Science > Program Content*,
which is exactly the information a fixed-size chunk of that table is missing. The detector found 14 sections that
match the handbook's table of contents.

![Chunk lengths](results/figures/fig2_chunk_lengths.png)

*Figure 2. Length of the embedded chunks for each strategy.*

Fixed-size and section-based chunks have similar sizes, so the difference between them comes from
where the text is cut and from the title prefix, not from chunk size.

**Text cleaning.** Before chunking I removed lines that repeat on most pages (the page header) and the dot leaders in
the table of contents. I applied this to all three strategies, so they all start from identical text.

### 2.3 Keeping the comparison fair

Everything except the chunking and retrieval step is the same for all three strategies:

| Component | Setting |
|---|---|
| Embedding model | `qwen3-embedding:0.6b` through Ollama |
| Vector store | ChromaDB (default L2 distance), one collection per strategy |
| LLM | `llama3.2:3b` through Ollama, temperature 0, context window 8,192 tokens |
| Prompt | the Lab 05 app's prompt: answer only from the context, cite `[Source N]`, reply *"I couldn't find that in the provided documents."* when the answer is missing, ignore instructions inside documents |
| Reranker | off, so I measure chunking alone |
| Chunk size | A and B both use 1,000 characters, 250 overlap and the top 4 chunks, so B differs only in where it cuts and in the title prefix |

### 2.4 Evaluation dataset

I wrote 32 questions about the handbook (details in the [dataset README](evaluation-dataset/README.md)): 6 facts,
6 programme-specific questions, 7 table lookups, 4 lists, 2 rules, 3 cross-section questions and 4 unanswerable
questions. Each has a reference answer, the key facts a correct answer must contain, and the gold page(s) where the
answer is. I checked every label against the handbook's module tables.

### 2.5 Metrics and scoring

| Metric | Meaning |
|---|---|
| **Hit rate** | share of answerable questions where at least one retrieved unit comes from a gold page |
| **MRR** (mean reciprocal rank) | 1 if the first relevant unit is ranked first, 1/2 if second, 1/3 if third, averaged |
| **Rank-1 rate** | share of answerable questions where the top result is relevant |
| **Answer accuracy** | the answer is correct (all key facts, no refusal), after my manual check |
| **Abstention accuracy** | unanswerable questions correctly refused |
| **False abstention rate** | answerable questions wrongly refused |
| **Context size, latency** | characters sent to the LLM, seconds per answer |

`evaluate.py` first scores each answer automatically by looking for the key facts. Keyword matching can be fooled, so
I then read all 96 answers (32 questions × 3 strategies) against the reference answers and recorded my own mark in
the `manual_correct` column. I changed three automatic marks:

* fixed-size **q14** to wrong: it gave the Computer Science award project code together with the Software Engineering one;
* fixed-size **q24** to correct: it answered the GPA question correctly but did not mention credits;
* section-based **q25** to wrong: it gave the 90 days and then said the duration was not specified.

For list questions I only counted an answer as correct if the list was complete and had nothing wrong added, and I
used the same rule for all three strategies. All accuracy figures below use my manual marks.

### 2.6 Setup and how to run

The experiment uses the Lab 05 environment (see the [main lab README](../README.md#27-how-to-run) for installing
Ollama, the models and `rag_env`). From the `Lab-05-RAG-Pipeline` folder, with `rag_env` active and Ollama running:

```powershell
python group-activity/src/evaluate.py
```

The switches at the top of `evaluate.py` choose what runs:

```python
RUN_FIXED = True           # 1. fixed-size chunking (baseline)
RUN_SECTION = True         # 2. section-based chunking
RUN_PARENT_CHILD = True    # 3. parent-child retrieval
RETRIEVAL_ONLY = False     # True = skip the LLM, retrieval metrics only
REBUILD_INDEX = False      # True = re-chunk and re-embed (after adding or changing PDFs)
```

Each strategy builds its own ChromaDB collection the first time it runs. The script writes one CSV per strategy plus
`summary.csv` and `by_type.csv` to `results/`. If a run is repeated, manual marks are kept for answers that did not
change. The figures come from the analysis notebook in `notebooks/`, which reads the saved results and does not need
Ollama.

| File | Purpose |
|---|---|
| `src/strategies.py` | text extraction, heading detection and the `FixedSize`, `SectionBased` and `ParentChild` classes |
| `src/evaluate.py` | runs the questions through each strategy, scores them and saves the results |
| `evaluation-dataset/questions.json` | the 32 questions |
| `results/<strategy>.csv` | one row per question: retrieved pages, answer, scores, manual mark, timings |
| `results/summary.csv`, `results/by_type.csv` | summary per strategy and per question type |
| `results/figures/` | figures 2 to 8 |
| `notebooks/chunking-comparison.ipynb` | analysis: metrics, figures and error analysis |

## 3. Results and Evidence

*Table 1. Results on 32 questions (28 answerable, 4 unanswerable).*

| Metric | Fixed-size (baseline) | Section-based | Parent-child |
|---|---|---|---|
| Hit rate | 0.96 | **1.00** | 0.89 |
| MRR | 0.74 | **0.94** | 0.77 |
| Rank-1 rate | 0.61 (17/28) | **0.89 (25/28)** | 0.68 (19/28) |
| Answer accuracy | **0.68 (19/28)** | **0.68 (19/28)** | 0.54 (15/28) |
| Abstention accuracy (4 unanswerable) | 1.00 | 1.00 | 1.00 |
| False abstention rate | 0.07 | **0.04** | 0.21 |
| Overall accuracy (32 questions) | 0.72 | 0.72 | 0.59 |
| Average context sent to the LLM | 3,376 characters | 3,817 characters | 5,459 characters |
| Average generation time | 1.67 s | 1.75 s | 1.71 s |

**Retrieval.** Section-based chunking found a gold page for every answerable question and put it first for 25 of 28
questions, against 17 for the baseline (Figure 3). Parent-child had the lowest hit rate, even though its two-page
parents make a page hit easier to score.

![Retrieval quality](results/figures/fig3_retrieval.png)

*Figure 3. Retrieval quality on the 28 answerable questions.*

**Answers.** All three strategies refused all four unanswerable questions. Fixed-size and section-based both answered
19 of 28 answerable questions correctly; section-based refused wrongly less often. Parent-child answered 15 and wrongly
refused 6 answerable questions (Figure 4).

![Answer quality](results/figures/fig4_answers.png)

*Figure 4. Answer quality. The key-fact score is the automatic partial-credit score.*

**By question type.** Section-based was best on table lookups (0.71 against 0.43), fixed-size on programme-specific
questions (0.83 against 0.67), and lists and cross-section questions were hard for every strategy (Figure 5).

![Accuracy by question type](results/figures/fig5_by_type.png)

*Figure 5. Answer accuracy by question type (groups of 2 to 7 questions).*

**Per question.** Six questions failed under every strategy. The strategies differed on nine (Figure 6): only
section-based answered q13 and q14 (the Computer Networks and Computer Science award-project codes); only fixed-size
answered q07 and q18; section-based and parent-child answered q19; fixed-size and parent-child answered q25; and
parent-child lost q08, q10 and q20, which the other two answered.

![Outcome per question](results/figures/fig6_per_question.png)

*Figure 6. Outcome of every question under each strategy.*

**Why answers were wrong.** I sorted every wrong answer into a retrieval miss (no gold page retrieved), a wrong refusal
(gold page retrieved, but the LLM said it could not find the answer) or a wrong answer (gold page retrieved, answer
wrong).

![Error types](results/figures/fig8_errors.png)

*Figure 8. Wrong answers by cause.*

| | Retrieval miss | Wrongly refused | Wrong answer | Total |
|---|---|---|---|---|
| Fixed-size | 1 (q13) | 1 (q26) | 7 | 9 |
| Section-based | **0** | 1 (q26) | 8 | 9 |
| Parent-child | 3 (q13, q14, q20) | 4 (q18, q21, q22, q26) | 6 | 13 |

**Cost.** Parent-child sent about 60% more text to the LLM than the baseline; section-based added about 13% for the
titles. Generation (about 1.7 s) and retrieval (80 to 90 ms) times were similar for all three on my PC (Figure 7).

![Cost per question](results/figures/fig7_cost.png)

*Figure 7. Average context size and generation time per question.*

## 4. Observations

**Ranking for this handbook.**

| Rank | Strategy | Reason |
|---|---|---|
| 1 | **Section-based** | best retrieval by a wide margin (MRR 0.94, no misses), fewest wrong refusals, only about 13% more context; tied with the baseline on answers |
| 2 | Fixed-size (baseline) | good enough for simple facts, but ranks the right chunk lower and mixes up programmes in tables |
| 3 | Parent-child | weakest retrieval and answers in my configuration, with the most context |

**1. Labelling chunks with their section mattered more than where the chunks end.** The biggest gain from
section-based chunking was in ranking: the right chunk was first for 25 questions instead of 17. The title prefix puts
the programme name into the embedded text, which is exactly what a question about a specific degree needs. q13 and
q14 show this most clearly: for q13 the baseline never retrieved the Computer Networks table, and for q14 it mixed
two programmes' award projects (*"CS401.6 and SE401.6"*), while the section-labelled chunks gave a clean answer.

**2. Better retrieval did not turn into more correct answers.** Section-based had no retrieval misses, so all 9 of its
errors happened with the right page in the context. With a 3B model, reading dense module tables became the
bottleneck. For example, on q07 it retrieved the Software Engineering table first and still called Artificial
Intelligence *Core*. This is why the two strategies tied on answer accuracy.

**3. Parent-child needs context in the children.** Its 400-character children are anonymous table fragments, so the
search often found the wrong programme (3 misses). Passing three whole sections of similar-looking tables then
confused the small model: it refused 4 times with the answer in front of it and swapped the answers to q07 and q08.
More context was not better context for this model.

**4. The grounding prompt worked for every strategy.** None of them invented an answer to the four unanswerable
questions (fees, the Dean's name, the First Class GPA, the next intake).

**5. Some failures are not about chunking.** q11 and q16 failed everywhere. In the extracted PDF text, the *YEAR 01 /
YEAR 02* headings come before the rows they belong to and some rows come out of order, so the model misreads which
year or column a module is in. No chunking strategy can fix that; it needs table-aware extraction.

**Challenges.**
* **Automatic scoring was not enough.** Keyword matching marked a mixed answer (q14) and a self-contradicting answer
  (q25) as correct, and a correct but shorter answer (q24) as wrong. Checking all 96 answers by hand fixed this, and
  it showed me why human evaluation is still needed.
* **Getting headings out of a PDF.** Plain text has no headings, so I had to use font sizes, and handle repeated
  headings by prefixing them with the programme name.
* **Checking the reference answers.** The same PDF extraction problem made it hard to confirm which year a module
  belongs to, so I rebuilt the tables from word positions on the page.

**Limitations.**
* **Small study.** One 20-page handbook and 28 answerable questions; one question changes accuracy by 3.6 percentage
  points, so small differences in answer accuracy are not meaningful. The retrieval difference (25 against 17 at
  rank 1) is the more reliable result. A 20-page document is also only moderately "long".
* **One author and one judge.** I wrote the questions and did the manual marking myself, which may favour certain
  phrasings or judgements.
* **One model, one run.** The results are for Llama 3.2 3B at temperature 0. A larger model may read tables better.
* **Heading detection is document-specific.** Font-size rules work for this handbook; a document that marks headings
  only with bold text, or a scanned PDF, would need a different detector.
* **No tuning per strategy.** Chunk sizes, `PARENT_K` and child size were fixed before the run; a tuned parent-child
  setup could rank higher.
* **Coarse retrieval metric.** A hit is counted per page, so a two-page parent scores a hit if either page is relevant.

**What I would try next.**
* Add the `[Section: title]` prefix to parent-child children as well, and pass only 1 or 2 parents.
* Table-aware extraction (for example PyMuPDF's `find_tables`) that turns each table row into a sentence such as
  *"Computer Science, Year 4, CS403.3 Artificial Intelligence, 3 credits, Core"*.
* Combine section-based chunking with the cross-encoder reranker that the Lab 05 app already supports.
* Test a larger LLM and more documents (other faculties' handbooks and regulations).

## 5. Learning Outcomes

### Summary

On the NSBM Computing Awards Handbook, **section-based chunking** was the best of the three strategies. It retrieved
the right page for every answerable question and ranked it first far more often than fixed-size chunking (MRR 0.94
against 0.74). It tied with the baseline on answer accuracy (19 of 28), because once retrieval was fixed the small
LLM's table reading became the limit. **Parent-child retrieval** came last in my configuration (15 of 28) because its
children lacked section context and its large parents confused the model. All three refused every unanswerable
question.

### What I learned

The most useful lesson was to evaluate retrieval and generation separately. If I had only looked at answer accuracy,
section-based chunking would have looked no better than the baseline. The page-level hit rate and MRR showed that it
had actually solved the retrieval problem, and the error analysis showed that the remaining errors came from the LLM.

I also learned that a technique's details matter more than its name. Parent-child retrieval is often presented as an
advanced method, but without section context in the children it did worse than the simple baseline here. Finally,
checking 96 answers by hand showed me that automatic keyword metrics can be wrong in both directions, and that a
small model can give an answer that contradicts itself while still containing the "right" keywords.

## References

1. Lewis, P., Perez, E., Piktus, A. et al. (2020) 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', *Advances in Neural Information Processing Systems*, 33, pp. 9459–9474.
2. Anthropic (2024) *Introducing Contextual Retrieval*. Available at: https://www.anthropic.com/news/contextual-retrieval
3. LangChain (2026) *Text splitters* and *ParentDocumentRetriever* documentation. Available at: https://python.langchain.com
4. Chroma (2026) *Chroma documentation*. Available at: https://docs.trychroma.com
5. Ollama (2026) *Ollama documentation*. Available at: https://docs.ollama.com
6. Artifex (2026) *PyMuPDF documentation*. Available at: https://pymupdf.readthedocs.io
7. Zhang, Y. et al. (2025) 'Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models', *arXiv:2506.05176*.
8. Meta AI (2024) *Llama 3.2: Revolutionizing edge AI and vision with open, customizable models*.
9. Voorhees, E. M. (1999) 'The TREC-8 Question Answering Track Report', *Proceedings of TREC-8*, pp. 77–82.
10. NSBM Green University, Faculty of Computing (n.d.) *UGC Computing Awards Handbook*. Provided by the module lecturer.
