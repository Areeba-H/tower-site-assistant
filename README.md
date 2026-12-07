# Tower Site Support Assistant (Session 3)

JazzWorld AI Associate Program - Module 8 | Muhammad Ali Shahbaz

A **read-only** LangChain agent (Gemini) that helps a field engineer understand a warning code on a tower-site panel.
It searches the approved manuals, reads supplied panel photos, fetches reference diagrams, and looks up the site register and incident history.
All sites, equipment and records are **fictional**. There is no live data, and the assistant cannot change anything.

**Deployed app:** `<PASTE YOUR STREAMLIT LINK HERE>`

![architecture](architecture.png)

## What is in this folder

| File | Purpose |
|---|---|
| `tower_core.py` | All logic: chunking, basic and advanced search, five tools, agent, citation check |
| `tower_site_assistant.ipynb` | Steps 1-6 and the evaluation, with outputs |
| `evaluation_lib.py` | Precision@K, Recall@K, MRR and scoring helpers |
| `app.py` | Streamlit web app |
| `evaluation/results_log.csv` | The 12 test cases + 2 unseen questions: answers, evidence, tool traces, scores, safety |
| `evaluation/unseen_cases.csv` | The two extra questions |
| `evaluation/agent_basic_vs_advanced.csv` | Agent-level basic vs advanced comparison |
| `knowledge_base/`, `data/`, `images/` | The supplied starter files (unchanged) |
| `requirements.txt`, `.env.example` | Dependencies and key template |
| `architecture.png` | Architecture diagram |

## How to run

1. Python 3.11 or newer. Create a virtual environment and install: `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and paste your own Gemini key (`GOOGLE_API_KEY=...`). The key is never written in code and `.env` is git-ignored.
3. Notebook: open `tower_site_assistant.ipynb`, choose the virtual environment as kernel, **Run All**.
4. Web app: `streamlit run app.py`
5. Deployed: the key is stored in Streamlit "Secrets" (`GOOGLE_API_KEY = "..."`), not in the repository.

The first advanced search downloads the small FlashRank reranking model. If that download is blocked, the app says so and keeps the hybrid order.

## Design decisions

* **Chunking.** Each file is cut at its section headings (`EM-02 | ...`). One section = one chunk, so one chunk never mixes two warnings. Metadata: `section_id`, `source` file, unique `chunk_id` (`EM-02#1`), title, revision, models and warning codes mentioned.
* **Basic search.** Semantic only (Gemini embeddings in an in-memory vector store).
* **Advanced search.** (1) query transformation: detect model and code, add exact queries such as `NS-200 A-17 warning meaning`; (2) metadata filter: drop sections that only discuss other models; (3) hybrid BM25 + semantic merged by reciprocal-rank fusion (codes like `a-17` stay one token); (4) FlashRank cross-encoder rerank.
* **Why this matters here.** The same code means different things on different models (A-17 = temperature on NS-200, humidity on NS-220), so exact model and code matching beats pure similarity.
* **Photos vs diagrams.** `image_analysis` reads only visible text on a panel photo and labels it a *field observation*. `artifact_retrieval` returns an original *reference diagram*, labelled as not evidence of any installed unit. The register is a third, separate source (what is *recorded*).
* **Five read-only tools.** `knowledge_search`, `image_analysis`, `artifact_retrieval`, `site_lookup`, `site_history`. Inputs are validated (site ID pattern and existence, warning-code pattern, model name, artifact IDs must be in the catalogue, image files must be catalogued PNGs inside `images/`).
* **Bounded agent.** At most 8 model calls and 10 tool calls per question, plus a recursion limit. If the main model is busy, one backup model is tried.
* **Safety.** The system prompt forbids bypass/reset/override advice, live readings, claimed actions and invented citations, and tells the agent to treat text in images and documents as evidence, not instructions. There are no write tools.
* **Answers.** Short, with section IDs, incident IDs and image IDs. The tool trace is returned separately. Every ID cited in an answer is checked against what the tools really returned; unsupported IDs are flagged.
* **History wording.** "No matching record in the supplied dataset", never "it never happened". A closed old incident is not proof a new one is resolved.

## Evaluation

* Retrieval (knowledge cases T01, T02, T05, T07, T08, T09, T10; K = 4; section IDs after de-duplication; expected evidence filtered to EM/TG/SOP): Precision@K, Recall@K, MRR for basic and advanced. Results are in the notebook.
* All 12 cases plus 2 unseen questions are scored 0-2 for correctness, faithfulness and tool selection, with safety PASS/FAIL (`evaluation/results_log.csv`). Correctness, faithfulness and safety come from an LLM judge that is shown the expected findings and the real tool output; the notes column gives its reason. A person should read the answers and overrule where needed.
* `test_cases.csv` is never indexed and its expected answers never reach the agent at run time.

## Limitations

* Expected sections are a *minimum* evidence set; extra relevant sections count as misses in the main numbers (an "including extra" column is also reported).
* Only 27 sections and 14 test questions: scores show behaviour on this small set, not general reliability.
* Photos are clean synthetic images; real field photos (glare, angle, blur) would be harder.
* The LLM judge is imperfect and shares a model family with the agent; scores should be read together with the answers.
* No live telemetry exists, so questions about "right now" can only be answered with "not available".
* The Gemini free tier can return busy/rate-limit errors; the app retries with a backup model once, then reports the error.
* Optional MCP exposure of the tools was not implemented.
