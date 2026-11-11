# Evaluation dataset

This folder holds the evaluation dataset I built for the Group 2 experiment (comparing fixed-size chunking,
section-based chunking and parent-child retrieval). It has three parts: the questions, their reference answers and
the supporting document they are answered from.

## Files

| File | Contents |
|---|---|
| [`questions.json`](questions.json) | 32 questions with reference answers, key facts, supporting document and gold pages |
| [`COMPUTING AWARD HANDBOOK_MOHE (2).pdf`](<COMPUTING AWARD HANDBOOK_MOHE (2).pdf>) | the supporting document |

## Supporting document

| | |
|---|---|
| **Title** | NSBM Green University, Faculty of Computing: UGC Computing Awards Handbook |
| **File name** | `COMPUTING AWARD HANDBOOK_MOHE (2).pdf` (provided by the lecturer for Lab 05) |
| **Location** | this folder (a copy of the file the app indexes from `Lab-05-RAG-Pipeline/data/pdfs/`) |
| **Size** | 20 pages (page 20 is blank), about 22,400 characters of text |

The handbook has a faculty introduction, the Dean's message, a table of contents and, for each of the five degree
programmes, an overview page followed by a module table (module code, name, credits, core or elective, per year).
These are the 14 sections my heading detector found, which also define the parents in parent-child retrieval:

| # | Section | Pages |
|---|---|---|
| 1 | Cover page (text before the first heading) | 1 |
| 2 | Faculty of Computing | 2 |
| 3 | Dean's Message | 3 |
| 4 | Table of Contents (and the list of UGC-approved degrees) | 4-5 |
| 5 | BSc in Management Information Systems (Special) | 6 |
| 6 | BSc in Management Information Systems (Special) > Program Content | 7-8 |
| 7 | BSc (Hons) in Software Engineering | 9 |
| 8 | BSc (Hons) in Software Engineering > Program Content | 10-11 |
| 9 | BSc (Hons) in Computer Science | 12 |
| 10 | BSc (Hons) in Computer Science > Program Content | 13-14 |
| 11 | BSc (Hons) in Computer Networks | 15 |
| 12 | BSc (Hons) in Computer Networks > Program Content | 16-17 |
| 13 | BSc in Multimedia | 18 |
| 14 | BSc in Multimedia > Program Content | 19 |

## Question format

Each entry in `questions.json` looks like this:

```json
{
  "id": "q07",
  "type": "programme_specific",
  "question": "Is Artificial Intelligence a core or an elective module in the BSc (Hons) in Software Engineering?",
  "reference_answer": "Elective (CS403.3, Year 4).",
  "key_facts": [["elective"]],
  "document": "COMPUTING AWARD HANDBOOK_MOHE (2).pdf",
  "gold_pages": [11],
  "answerable": true
}
```

| Field | Meaning |
|---|---|
| `id` | question number (q01 to q32) |
| `type` | question type (see below) |
| `question` | the question asked to the assistant |
| `reference_answer` | the correct answer, written by me from the handbook |
| `key_facts` | facts a correct answer must contain; each inner list holds accepted wordings of one fact |
| `document` | the supporting document (`null` for unanswerable questions) |
| `gold_pages` | the page(s) where the answer is found, used for the retrieval metrics |
| `answerable` | `false` for the 4 questions the handbook cannot answer |

## Question types

| Type | n | What it tests | Example |
|---|---|---|---|
| `fact` | 6 | a single fact written in prose | What is the email address of the Faculty of Computing? |
| `programme_specific` | 6 | the same module in different programmes, the main weakness of fixed chunks | Is Artificial Intelligence core or elective in BSc (Hons) Software Engineering? |
| `table_lookup` | 7 | one row of a module table | What is the module code of the MIS Special Award Project? |
| `list` | 4 | several rows or items from one section | List the core Year 4 modules of BSc (Hons) Computer Networks. |
| `rule` | 2 | regulations in footnotes and overview text | Does the internship count towards the GPA? |
| `cross_section` | 3 | information spread over several sections | Which programmes are 3 years long instead of 4? |
| `unanswerable` | 4 | correct refusal when the answer is not in the documents | What are the tuition fees for Computer Science? |

## How I checked the labels

I checked every reference answer and gold page against the handbook. For the module tables I rebuilt each table
row from the positions of the words on the page (code, name, credits and type on one line), because the plain text
extraction puts the year headings and some rows out of order. This confirmed, for example, that Cryptography
(CS302.3) is an elective in Computer Science, that Network Security (CN204.3) is a Year 2 module in Computer
Networks, and that Software Engineering does not offer Entrepreneurship (BS402.3). None of the four unanswerable
questions is answered anywhere in the handbook.
