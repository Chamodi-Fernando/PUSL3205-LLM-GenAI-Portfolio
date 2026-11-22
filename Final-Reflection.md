# Final Reflection: PUSL3205 Practical Portfolio

| | |
|---|---|
| **Student** | Ilekuttige Fernando (10967060) |
| **Module** | PUSL3205 Large Language Models and Generative AI |

## Overview

The six labs in this module followed the path of language technology from simple to complex: a traditional machine
learning classifier (Lab 01), using an LLM as a design partner (Lab 02), building a small Transformer from scratch
(Lab 03), fine-tuning a pre-trained model (Lab 04), retrieval-augmented generation (Lab 05) and finally AI agents that
use tools (Lab 06). Each lab built on the one before, and doing them in order changed how I think about LLMs. At the
start I saw them as a single black box; now I see them as a set of parts (tokens, attention, training data, adapters,
retrieval and tools) that can each be inspected, changed and tested.

## What I learned across the labs

**How language models work inside.** Lab 01 showed that text has to become numbers before a model can use it, and
that a Bag of Words model fails on negation and sarcasm because it ignores word order. Lab 03 explained why
Transformers do not have this problem. Writing attention and the causal mask by hand, and seeing that a language model
is really a classifier choosing the next character, was the point where the theory from lectures became clear to me.
Comparing my tiny model with real LLMs also showed how much their ability depends on scale: more data, more
parameters and more training.

**Adapting a model versus giving it knowledge.** Lab 04 showed that LoRA and QLoRA can fine-tune a model on a free
GPU by training only a small adapter, and that fine-tuning changed the model's style reliably but taught exact facts
poorly. Lab 05 solved the facts problem in a different way: instead of changing the model, the right parts of the
documents were retrieved and given to it at question time. Seeing both approaches on similar tasks helped me
understand when each one is the right choice: fine-tuning for behaviour and style, RAG for facts that must be correct
and up to date.

**From answering to acting.** Lab 06 put the pieces together. The agent used the Lab 05 knowledge base as one of its
tools, alongside memory, desktop tools and Google Calendar. It also showed me that giving a model the power to act
needs safety designed into the code, such as limiting what tools can do and asking a person before real changes are
made.

**Hallucination was a theme in almost every lab.** The fine-tuned models in Lab 04 confidently answered questions
they were never taught, Llama 3.2 invented what "RAG" stands for in Lab 05, and in Lab 06 the agent made up answers
whenever it skipped its search tool. The most effective protections I found were grounding the model in retrieved
documents, telling it clearly to say when it does not know, and checking the outputs instead of trusting how
confident they sound.

**Evaluating carefully.** The most important general skill I developed was testing models in a fair and repeatable
way. Changing one setting at a time in Lab 03, watching validation loss for over-fitting in Lab 04, measuring
retrieval and generation separately in the Lab 05 group activity, and saving every tool call in Lab 06 each showed me
something that a few demo examples would have hidden. I also learned that automatic checks can be wrong, and that
reading the actual outputs is still necessary.

## Practical skills

Through the labs I became comfortable with Google Colab and its GPU limits, Hugging Face Transformers, PEFT and TRL,
running local models with Ollama, LangChain, ChromaDB, Streamlit, SQLite and the Google Calendar API. I also improved
at practical work around the models: managing Python environments, keeping secrets out of the repository, choosing
lighter libraries when hardware was limited, and tracing errors back to their real cause, such as library defaults
that did not suit the T4 GPU. Keeping this portfolio in one GitHub repository, with a write-up, results and evidence
for every lab, taught me to document my work as I go rather than at the end.

## Challenges

The main challenges were limited hardware and time. GPU memory and Colab session limits shaped the experiments in
Labs 03 and 04, and the local 3B model in Labs 05 and 06 was much weaker than cloud models, especially at reading
tables and at multi-step reasoning. Library versions changed quickly, and several errors came from incompatible
versions rather than from my own code. Lab 02 also showed me a different kind of challenge: an LLM can produce a full
product concept very quickly, but accepting its first answer without questioning it leaves weaknesses unnoticed.

## Looking ahead

This module gave me a practical foundation in how LLMs are built, adapted, grounded and extended with tools. Many of
the labs had exercises and extensions that I could only explore partly within the lab time. In future, I hope to
experiment more with these exercises, for example trying stronger models for multi-step agents, larger datasets for
fine-tuning and better retrieval methods. I also want to learn the underlying concepts in more depth, such as the
mathematics of attention, how training is scaled to large models, and how LLM systems are evaluated and made safe,
so that I can use these techniques with more confidence in my own projects.
