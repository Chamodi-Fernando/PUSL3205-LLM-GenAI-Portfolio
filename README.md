# PUSL3205 - Large Language Models and Generative AI: Practical Portfolio

| | |
|---|---|
| **Student** | Ilekuttige Fernando (10967060) |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Module leader** | Ms. Thilini Bakmeedeniya |
| **Assessment** | P1 - Practical Portfolio |

This repository is my practical portfolio for PUSL3205, updated progressively throughout the module. Each laboratory session has its own folder. Every folder has a `README.md` that documents the lab under five headings:

1. Objective
2. Tasks and Implementation
3. Results and Evidence
4. Observations
5. Learning Outcomes

The README is supported by the lab's notebooks or code, results and screenshots.

## Laboratory sessions

| Lab | Title | Date | Type | Documentation |
|-----|-------|------|------|---------------|
| 01 | Sentiment analysis with traditional ML (Bag of Words + Linear SVM) | 19 Sep 2026 | Individual, notebook | [Lab-01-Machine-Learning](Lab-01-Machine-Learning/README.md) |
| 02 | LLMs in everyday life: *Sipwise* | 03 Oct 2026 | Group activity (Group 4) | [Lab-02-LLM-Everyday-Life](Lab-02-LLM-Everyday-Life/README.md) |
| 03 | Developing a tiny Transformer language model (character-level, TinyStories) | 10 Oct 2026 | Individual, notebook | [Lab-03-Tiny-Transformer](Lab-03-Tiny-Transformer/README.md) |
| 04 | Fine-tuning Qwen2.5-0.5B with LoRA and QLoRA (fictional computer shop dataset) | 17 Oct 2026 | Individual, notebook | [Lab-04-Fine-Tune](Lab-04-Fine-Tune/README.md) |
| 05 | RAG pipeline: a local NSBM university assistant, plus a chunking comparison (Context-Aware / Hierarchical RAG) | 31 Oct 2026 | Individual, local Python app + group activity (Group 2, done individually) | [Lab-05-RAG-Pipeline](Lab-05-RAG-Pipeline/README.md) |
| 06 | AI agents with Ollama: tool calling, SQLite memory, RAG as a tool and Google Calendar (Parts A to D) | 14 Nov 2026 | Individual, local Python app | [Lab-06-AI-Agents](Lab-06-AI-Agents/README.md) |

The [Final Reflection](Final-Reflection.md) summarises the practical knowledge and skills I gained across the module.

## Repository structure

```
PUSL3205-LLM-GenAI-Portfolio/
├── README.md                  this overview
├── Final-Reflection.md        end-of-module reflection
├── requirements.txt           Python libraries for the notebook labs (Lab 01, 03 and 04)
└── Lab-XX-<Topic>/
    ├── README.md              lab documentation
    ├── notebooks/             Jupyter / Colab notebooks (with outputs saved)
    ├── src/                   Python scripts, for labs that are not notebook-based
    ├── figures/               plots and charts produced by the notebooks or code
    ├── results/               metrics, tables and model outputs
    ├── screenshots/           screenshots as evidence of the work
    └── group-activity/        group labs: members, outcomes, discussion summary
```

A lab only contains the subfolders it needs.

## How to run the notebooks

- **Google Colab:**
  1. Open Colab and choose **File → Open notebook → GitHub**.
  2. Select a notebook from a lab's `notebooks/` folder.
  3. For GPU labs, enable the GPU in **Runtime → Change runtime type**.
- **Locally:** run `pip install -r requirements.txt`, then open the notebook in VS Code or Jupyter.
- **Lab 05** is a local Python application (Ollama, ChromaDB, Streamlit) rather than a notebook lab. It has its own `requirements.txt`, and its README explains the setup.
- **Lab 06** is also a set of local Python scripts (Ollama, LangChain, SQLite, Google Calendar API). It has its own `requirements.txt`, and its README explains the setup, including the Google sign-in files that are not committed.
