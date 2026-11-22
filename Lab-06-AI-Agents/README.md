# Lab 06: AI Agents

| | |
|---|---|
| **Laboratory session** | Lab 06, building a tool-using AI agent with Ollama (Parts A to D) |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | Ilekuttige Fernando (10967060) |
| **Date** | 14 November 2026 |
| **Type** | Individual, local Python application (no notebook) |
| **Environment** | Local Windows 11 PC, VS Code, Python 3.13, Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`), LangChain, SQLite, ChromaDB, Google Calendar API |
| **Code** | [`src/`](src/) |

---

## 1. Objective

A chatbot can only answer with text. An **AI agent** uses an LLM as a "brain" that can also *act*: it is given tools
(normal Python functions), decides which tool a request needs, runs it, reads the result and then answers. This
repeats in a loop (reason, act, observe) until the LLM has enough information to reply.

The aim of this lab was to build such an agent around a local LLM (Llama 3.2 3B through Ollama) and extend it step by
step. As instructed for the portfolio, Parts A to D were completed (Part E, the n8n workflow, is not included):

1. **Part A:** a calculator agent that uses the Windows Calculator, then the same agent with six desktop tools.
2. **Part B:** an agent that remembers what the user tells it in SQLite, even after a restart.
3. **Part C:** the Lab 05 knowledge base (the NSBM Computing Awards Handbook) added as a search tool.
4. **Part D:** Google Calendar tools to check the schedule and create events, with a human approval step.

Each part was tested with a fixed set of queries, so the agent's tool choices and answers could be measured, not only
shown in screenshots.

## 2. Tasks and Implementation

Python scripts were used instead of a notebook, because Part A controls the Windows desktop and the LLM runs locally
in Ollama, which Colab cannot do. The code is in [`src/`](src/):

```
src/
├── config.py                    shared settings (models, folders, time zone, calendar)
├── agent_core.py                LLM setup and the agent loop, used by every part
├── tools/                       desktop_tools, memory_tools, rag_tools, calendar_tools
├── part_a_calculator_agent.py   Part A, written step by step like the lab sheet
├── part_a_multi_tool_agent.py   Part A exercise
├── part_b_memory_agent.py       Part B
├── part_c_rag_agent.py          Part C
├── part_d_calendar_agent.py     Part D
├── run_tests.py                 runs the test queries and saves the results
└── check_setup.py               checks Ollama, the Lab 05 database and Google Calendar
```

Each part builds on the previous one: only the list of tools and the system prompt change, and the agent loop is
shared. A virtual environment, `agent_env`, was created with the libraries in [`requirements.txt`](requirements.txt).
Secrets (the calendar ID and an API key) are kept in a gitignored `.env` file; [`.env.example`](.env.example) shows
which values are needed.

### 2.1 The agent loop

The lab sheet's steps (initialise the LLM, create tools, register them, run the loop) are implemented once in
[`src/agent_core.py`](src/agent_core.py). Each tool is a Python function with the `@tool` decorator. Its name,
arguments and docstring become the description the LLM reads, so the docstrings were written as short instructions to
the model ("Use this for any arithmetic"). The core of the loop is:

```python
llm_with_tools = llm.bind_tools(tools)            # register the tools with the LLM
for steps in range(1, max_steps + 1):
    ai = llm_with_tools.invoke(messages)          # the LLM answers or asks for tools
    messages.append(ai)
    if not ai.tool_calls:                         # no tool call: this is the final answer
        answer = text_of(ai)
        break
    for call in ai.tool_calls:                    # run every tool the LLM asked for
        result = tools_by_name[call["name"]].invoke(call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
```

The loop stops after 6 LLM calls so a confused model cannot loop forever. An invented tool name or a failing tool is
returned to the model as an error message instead of crashing the program, and every tool call is recorded in a trace
for the tests. The model runs at temperature 0, so the same question gives the same tool choices each time.

### 2.2 Part A: calculator agent and desktop tools

[`src/part_a_calculator_agent.py`](src/part_a_calculator_agent.py) follows the lab sheet's steps 3 to 8 in one file.
The calculator tool starts `calc.exe`, waits for its window and types the calculation with PyAutoGUI. The result
returned to the LLM is worked out in Python. Python's `eval()` was not used, because the expression comes from the LLM
and `eval()` could run any code. A small evaluator built on Python's `ast` module allows only numbers, brackets and
the four operators instead.

For the exercise, the agent was given six tools ([`src/tools/desktop_tools.py`](src/tools/desktop_tools.py)):

| Tool | What it does |
|---|---|
| `calculator` | Works out the expression and shows it in the Windows Calculator |
| `get_current_datetime` | Returns the date, weekday and time in Asia/Colombo time |
| `write_in_notepad` | Opens Notepad and types the given text |
| `search_files` | Searches a folder and its subfolders by extension or part of a name |
| `create_text_file` | Creates a text file with the given content |
| `get_system_info` | Returns the operating system, processor, CPU cores and memory |

Because the agent can now change files, the file tool only creates text files, never overwrites an existing file,
and saves to a sandbox folder (`data/sandbox/`) when no folder is given. The tests used folders inside the repository:
the Lab 05 `data` folder for the PDF search and the sandbox for file creation.

### 2.3 Part B: agent with memory

[`src/part_b_memory_agent.py`](src/part_b_memory_agent.py) uses two kinds of memory. **Short-term memory** is the chat
history of the current session, which is lost when the program closes. **Long-term memory** is a SQLite database
(`data/memory.db`): after each turn, what the user said is saved as a row with a timestamp. Questions are not saved,
because they contain no new facts about the user.

The new tool, `memory_search` ([`src/tools/memory_tools.py`](src/tools/memory_tools.py)), splits the query into
keywords, drops common words such as "what" and "my", and returns the stored messages that share the most keywords.
If nothing matches, it returns the five most recent memories. SQLite was chosen over a vector database because these
memories are short facts ("My name is Alex") that keyword search handles well, and one file keeps them after a
restart. A vector database is better for searching long documents by meaning, which is Part C's job. Starting the
agent with `--no-memory` removes the tool and the history, so both versions could be compared.

### 2.4 Part C: RAG as a tool

In Lab 05, retrieval and generation ran as one fixed sequence. Here only the **retrieve** step became a tool,
`rag_search` ([`src/tools/rag_tools.py`](src/tools/rag_tools.py)). It runs the same search as Lab 05 (top 4 chunks) on
the same Chroma collection and embedding model, so nothing was embedded again, and returns the chunks with their page
numbers. The agent's own LLM reads them and writes the answer. Because this happens inside the loop, the agent can
skip the search, search more than once, or combine the handbook with memory or the calculator.

Both labs have a module called `config.py`, so importing Lab 05's code would have loaded the wrong settings. The tool
therefore loads Lab 05's `config.py` from its file path under another name. The Part C agent
([`src/part_c_rag_agent.py`](src/part_c_rag_agent.py)) has the calculator, `memory_search` and `rag_search`. Its
system prompt tells it to search the handbook for NSBM questions, cite the page, search each part of a multi-part
question separately, check memory for questions about "my degree", and reply *"I couldn't find that in the
handbook."* instead of guessing. The context window was raised to 8,192 tokens because two searches put about eight
chunks into one conversation.

### 2.5 Part D: Google Calendar tools

Two tools were added in [`src/tools/calendar_tools.py`](src/tools/calendar_tools.py): `get_calendar_events(date)`
lists one day's events, and `create_calendar_event(title, date, start_time, duration_minutes)` adds an event. The lab
sheet mentions an API key, but an API key cannot access a personal calendar, so the program signs in with **OAuth**.
A Google Cloud project was created with the Calendar API enabled and a "Desktop app" client downloaded as
`credentials.json`. The first run opens a browser to sign in and saves `token.json`. Only the `calendar.events`
permission is requested, and a separate test calendar is used. Both files are gitignored.

Creating an event changes something real, so a **human approval step** was added. Before `create_calendar_event`
runs, the script prints the event details and asks *"Create it? (y/n)"*. If the answer is no, the tool is not run and
the agent is told so. The check is in the loop's code, so the model cannot skip it. A small model also cannot know
today's date, so [`src/part_d_calendar_agent.py`](src/part_d_calendar_agent.py) writes today's and tomorrow's dates
into the system prompt, which lets it turn "tomorrow at 3 pm" into `2026-11-23` and `15:00`.

### 2.6 Testing method

[`src/run_tests.py`](src/run_tests.py) runs a fixed list of queries per part and saves one CSV row per query in
[`results/`](results/), with the full tool-call traces in [`results/traces/`](results/traces/). The tests were run on
22 November 2026. Every query starts with an **empty chat history**, so in Parts B to D earlier facts can only come
from SQLite. Three things were checked: whether the expected tools were called (and none when none was needed),
whether the answer contained the expected fact, and in Part D whether events were created with the right date and
time. The Part C questions came from the Lab 05 evaluation set, so their answers were already known. Before each run
the test memory file is emptied and, in Part D, a known event ("PUSL3205 lecture", 14:00 to 16:00) is added and
events from earlier runs are removed. In the approval test, the approval step answered *no*.

### 2.7 How to run

From the `Lab-06-AI-Agents` folder in PowerShell, with Ollama running:

```powershell
python -m venv agent_env
.\agent_env\Scripts\Activate.ps1
pip install -r requirements.txt         # then copy .env.example to .env; Part D needs credentials.json

python src/check_setup.py
python src/part_a_multi_tool_agent.py   # likewise part_a_calculator_agent, part_b_memory_agent (--no-memory),
                                        # part_c_rag_agent, part_d_calendar_agent
python src/run_tests.py --part a        # also b, b_no_memory, c, d
```

Part C needs the Lab 05 database. If `Lab-05-RAG-Pipeline/chroma_db` is missing, it is rebuilt with
`python src/ingest.py` in the Lab 05 folder.

## 3. Results and Evidence

| Part | Agent | Queries | Correct tool choice | Correct answer | Average time |
|---|---|---|---|---|---|
| A | Six desktop tools | 9 | 8 / 9 | 3 / 4 | 4.4 s |
| B | With SQLite memory | 11 | 7 / 7 | 5 / 6 | 1.0 s |
| B | Without memory (baseline) | 11 | 2 / 7 | 1 / 6 | 1.3 s |
| C | RAG + memory + calculator | 11 | 7 / 10 | 7 / 10 | 5.0 s |
| D | Part C + Google Calendar | 6 | 6 / 6 | 2 / 4 | 6.1 s |

*Table 1. Test results with `llama3.2:3b`. Not every query has a checkable answer, and statements such as "My name is
Alex." are not scored, so the totals differ between columns. In Part D, 2 of 3 events were created with the right
inputs.*

### 3.1 Part A

The calculator agent opened the Windows Calculator, typed `25*4` and answered 100 (Screenshot 1).

![Calculator agent](screenshots/part_a/01_calculator_agent.png)

*Screenshot 1. The step-by-step calculator agent calling the calculator tool.*

| Query | Tool called | Result |
|---|---|---|
| Calculate 25 × 4 | calculator | 100, correct |
| What is the date today? | get_current_datetime | Sunday, 22 November 2026, correct |
| Open Notepad and write Hello Students | write_in_notepad | Text typed in Notepad |
| Find all PDF files in `...\Lab-05-RAG-Pipeline\data` | search_files | Found the handbook in the `pdfs` subfolder |
| Create a file called test.txt ... with Hello World | create_text_file | [`data/sandbox/test.txt`](data/sandbox/test.txt) created |
| Show my computer specifications | get_system_info | Windows 11, 10 cores / 16 threads, 15.7 GB RAM |
| What is (120 + 80) / 4? | calculator | 50, correct |
| Hi, how are you today? | write_in_notepad (none expected) | Opened Notepad and typed its own reply |
| What time is it now, and what is 15% of 2400? | get_current_datetime, calculator | Time correct, but 15% of 2400 given as **36000** |

*Table 2. Part A test queries ([`results/part_a_ollama.csv`](results/part_a_ollama.csv)).*

![Notepad tool](screenshots/part_a/04_test3_notepad.png)

*Screenshot 2. The Notepad tool typing "Hello Students". Screenshots of the other tests are in
[`screenshots/part_a/`](screenshots/part_a/).*

### 3.2 Part B

Without memory, the agent could not recall a name given in the previous message (Screenshot 3). With memory, the
message was saved to SQLite ([screenshot](screenshots/part_b/02_with_memory_saved.png)), and after the program was
closed and started again the agent found the name with `memory_search` (Screenshot 4).

![Without memory](screenshots/part_b/01_without_memory.png)

*Screenshot 3. The agent without memory forgets the name.*

![With memory after restart](screenshots/part_b/03_with_memory_after_restart.png)

*Screenshot 4. After a restart, the agent with memory finds the name in SQLite.*

In the tests, four facts were given first ("My name is Alex.", "I am a third-year computing student at NSBM.", "My
favourite programming language is Python.", "I live in Kandy."), then each question was asked with an empty history:

| Question | With memory | Without memory |
|---|---|---|
| What is my name? | Your name is Alex. | I don't have information about your name. |
| Where do I live? | You live in Kandy. | I don't have information about your location. |
| What is my favourite programming language? | Python | No information |
| Which year of study am I in? | Your third year. | **Your second year.** (made up) |
| What is my favourite food? (never told) | No information | No information |
| Calculate 25 * 4 and also tell me my name. | Your name is Alex. (100 left out) | I don't know your name. |

*Table 3. The same questions with and without memory ([`results/part_b_ollama.csv`](results/part_b_ollama.csv),
[`results/part_b_no_memory_ollama.csv`](results/part_b_no_memory_ollama.csv)).*

### 3.3 Part C

In Screenshot 5, the agent was told the degree was Computer Science, then asked about "that degree program". It
searched the handbook and answered from page 12 that it is a four-year programme.

![RAG agent](screenshots/part_c/01_rag_agent_chat.png)

*Screenshot 5. The Part C agent: a memory search for a statement, then a handbook search with a cited page.*

| Question | What the agent did | Answer |
|---|---|---|
| Email address of the Faculty of Computing? | rag_search | soc@nsbm.lk (page 2), correct |
| Internship length and year in the BSc in Multimedia? | rag_search | 90 days, third year, correct |
| Award project codes for Computer Science **and** Computer Networks? | one search with both parts | Codes "not specified" (wrong: CS401.6, CN401.6) |
| Is AI core or elective in Software Engineering, and in Computer Science? | one search with both parts | "Core in both", unrelated citations (wrong) |
| CS degree years plus a 2-year MSc? | calculator only, no search | 3 + 2 = 5 (wrong: 4 + 2 = 6) |
| Tuition fees for Computer Science? | rag_search | "I couldn't find ... in the handbook", correct |

*Table 4. Selected Part C queries. All 11 are in [`results/part_c_ollama.csv`](results/part_c_ollama.csv).*

### 3.4 Part D

The agent created a study session for the next day after the approval prompt was answered with *y* (Screenshot 6),
and the event appeared in Google Calendar (Screenshot 7).

![Calendar agent](screenshots/part_d/01_calendar_agent_chat.png)

*Screenshot 6. The Part D agent checking today's schedule and creating an event after approval.*

![Event in Google Calendar](screenshots/part_d/02_google_calendar_event.png)

*Screenshot 7. The event in Google Calendar (Monday 23 November, 4 to 5 pm).*

| Query | Tools called | Result |
|---|---|---|
| What is on my schedule today? | get_calendar_events | "A lecture from 2:00 PM to 4:00 PM": right time, title left out |
| Am I free today at 15:00? | get_calendar_events | "You have a lecture from 14:00 to 16:00", correct |
| Create an event called Group project meeting tomorrow at 3 pm for 1 hour. | create_calendar_event | Created for 2026-11-23 at 15:00, correct |
| Do I have anything on my calendar tomorrow? | get_calendar_events | Listed both events, correct |
| Find the CS honours award project code, then create an event called '\<module code\> planning' tomorrow at 10:00 | rag_search and create_calendar_event **in the same step** | Event titled "\<module code\> planning" |
| Add an event called Cancel test today at 18:00. (approval: *no*) | create_calendar_event (blocked) | No event created, but the reply was "I couldn't find that in the handbook." |

*Table 5. Part D test queries ([`results/part_d_ollama.csv`](results/part_d_ollama.csv)).*

## 4. Observations

**Clear requests were handled well.** When a request clearly matched one tool, the 3B model nearly always chose it
and filled in sensible arguments: all six lab sheet queries in Part A, every memory question in Part B, the
single-fact handbook questions in Part C and every calendar question in Part D. It also converted phrases such as
"3 pm tomorrow" into the formats the tools needed. Tool descriptions written as instructions, plus a system prompt
saying when to use each tool, were enough for this kind of request.

**The model used tools when none were needed.** A greeting made the agent open Notepad and type its own reply. The
same habit appeared in every part: the baseline agent called the calculator for every statement, the memory agent
searched memory whenever the user only shared a fact, and "What is the capital of France?" triggered a memory search.
The prompts said not to, but a small model seems to treat available tools as a reason to use one. This also explains
the short, unfriendly replies of the memory agent: told *"My name is Alex."*, it searched the still-empty memory,
followed the rule *"if memory does not contain the answer, say you do not know"* and replied *"I don't know yet."*

**The right tool did not always get the right input.** For "15% of 2400" the agent called the calculator with
`15 * 2400`, so it answered 36,000 instead of 360. The tool was correct; the model wrote the wrong expression. In
Part D, the event title "Study session tomorrow" kept a word that only described the date. Mistakes like these are
hard to see from the final answer, which is why every tool input was saved in the traces.

**The agent never took a second step.** The most important finding is that all 48 test queries used exactly two LLM
calls: one to choose tools and one to write the answer. The loop allows six, but the model never read a tool result
and then called another tool. For two-part handbook questions, both parts were merged into one search, so the chunks
came from one part of the handbook and the answer was wrong or made up. When a handbook result was needed to create a
calendar event, `rag_search` and `create_calendar_event` were called *together*, before the module code was known,
and the event was saved as "\<module code\> planning". For "my degree" questions, memory was skipped. Writing "search
each part separately" in the prompt did not change this, so real multi-step reasoning seems to need a stronger model
than Llama 3.2 3B.

**Grounding only works when the tool is used.** When the agent searched, its answers were correct, cited real pages
and refused the tuition fee question. When it skipped the search, it answered from its own knowledge and said the
Computer Science degree is three years, although the same agent said "four-year programme" in Screenshot 5 after
searching. Likewise, the Part B baseline invented "second year" for a fact it could not know.

**Keyword memory worked, with limits.** All four stored facts were found with an empty history, and the memory
survived a restart, which a chat history cannot do. However, for "Where do I live?" the model searched for "home",
which does not match "I live in Kandy"; the answer was only right because the tool falls back to recent memories.
With many memories, embeddings would match different wording better than keywords.

**The approval step worked even when the model did not.** In the approval test no event was created, because the
check is in code, but the model's reply ("I couldn't find that in the handbook") had nothing to do with what
happened. In the interactive run it asked *"Would you like to approve this event?"* after the event was already
created. Actions with real effects should be protected by code, not by prompt instructions, and a small model's reply
cannot be trusted to describe what it did.

**Challenges.** A comparison with Gemini through its API was planned, and the code has a `--model gemini` switch, but
every Gemini model returned *503 UNAVAILABLE (high demand)*, so all results are from `llama3.2:3b`. The Windows
Calculator in Standard mode cannot type brackets, so such expressions were calculated but not shown in the app. The
calendar needed OAuth and a test-user entry in Google Cloud instead of an API key. The first scoring of Part A marked
"36000" as correct because it contains "360", so the check was changed to match whole numbers and the results were
scored again. Fair memory tests needed an empty history per question, a separate memory file and a cleaned calendar.

**Limitations.** Each part was tested with only 6 to 11 queries, one model and one run, and the answer checks look
for key words, so the results show clear patterns rather than precise accuracy figures.

## 5. Learning Outcomes

### Summary

A local AI agent was built in four stages around Llama 3.2 3B: desktop tools that control Windows apps, long-term
memory in SQLite, the Lab 05 handbook as a RAG tool, and Google Calendar tools protected by human approval. The agent
chose the right tool for clear single-step requests and gave grounded answers whenever it searched. Its main
weaknesses were unnecessary tool calls, wrong tool inputs and, above all, never taking more than one step, so it could
not use one tool's result to decide the next.

### What I learned

* An agent is not a special kind of model. It is an LLM in a loop that can call normal Python functions, and the tool
  descriptions and system prompt are what it uses to decide what to do.
* How tool calling works underneath: the model replies with a tool name and arguments instead of text, my code runs
  the tool, and the result goes back to the model as a message.
* Giving an LLM tools gives it power to act, so safety has to be designed in: no `eval()` on model output, limits on
  file tools, a step limit, and approval in code before real changes.
* The difference between short-term memory (chat history) and long-term memory (a database), and that SQLite suits
  small facts while a vector database suits searching documents by meaning.
* When RAG becomes a tool, the agent decides when and what to search, which makes it flexible but also lets it skip
  the search and guess.
* Small local models are good enough for simple tool use but not for multi-step reasoning. This only became clear
  from saving the traces and testing the same questions in a fixed way, not from a few demos.

## References

1. Yao, S., Zhao, J., Yu, D. et al. (2023) 'ReAct: Synergizing Reasoning and Acting in Language Models', *International Conference on Learning Representations (ICLR 2023)*.
2. Schick, T., Dwivedi-Yu, J., Dessì, R. et al. (2023) 'Toolformer: Language Models Can Teach Themselves to Use Tools', *Advances in Neural Information Processing Systems*, 36.
3. LangChain (2026) *LangChain documentation: tool calling*. Available at: https://python.langchain.com
4. Ollama (2026) *Ollama documentation*. Available at: https://docs.ollama.com
5. Meta AI (2024) *Llama 3.2: Revolutionizing edge AI and vision with open, customizable models*.
6. Sweigart, A. (2026) *PyAutoGUI documentation*. Available at: https://pyautogui.readthedocs.io
7. Python Software Foundation (2026) *sqlite3: DB-API 2.0 interface for SQLite databases*. Available at: https://docs.python.org/3/library/sqlite3.html
8. Chroma (2026) *Chroma documentation*. Available at: https://docs.trychroma.com
9. Google (2026) *Google Calendar API: Python quickstart*. Available at: https://developers.google.com/workspace/calendar/api/quickstart/python
