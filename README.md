# PUSL3205 – LLM & Generative AI: Lab Portfolio

**Student:** ICKS Fernando (31358/10967060)

Daily lab work for the PUSL3205 module. Each lab has its own folder containing:
- a **notebook** (code with markdown explanations, ending in a summary), and
- a **written report** describing the aim, method, results and findings.

| Lab | Date | Topic | Notebook | Report |
|-----|------|-------|----------|--------|
Lab 01 | 19 Sep 2026 | Sentiment analysis – BOW + Linear SVM | [lab-01.ipynb](labs/lab-01/lab-01.ipynb) | [report](labs/lab-01/report.md) |
Lab 02 | 03 Oct 2026 | LLMs in everyday challenges: Sipwise (Group 4) | N/A (presentation) | [report](labs/lab-02/report.md) |

## Repository structure
```
labs/lab-XX/
    lab-XX.ipynb     notebook: code + explanations
    report.md        written lab report
    images/          figures used in the report
templates/           starting points for new notebooks and reports
```

## How to run
- **Colab (GPU):** File → Open notebook → GitHub, then select a notebook.
  Enable GPU via Runtime → Change runtime type.
- **Local:** `pip install -r requirements.txt`, then open in VS Code / Jupyter.

## Full lab outputs (Google Drive)

GitHub holds the notebooks, reports and plots. Trained models, evaluation
metrics and other output files are too large for GitHub, so they are kept in a shared Google Drive folder (view only):

📁 **[PUSL3205 lab outputs on Google Drive]
(https://drive.google.com/drive/folders/15C7eQbP99LQvbPTeWOIoKN7JGoZgatc8?usp=sharing)**

Each lab's folder contains `models/`, `outputs/` (metrics, predictions) and `plots/`.
