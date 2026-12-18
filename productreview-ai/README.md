# ProductReview AI: Product Feedback Intelligence

ProductReview AI is a Generative-AI product feedback intelligence platform. It collects public product reviews, analyses sentiment and recurring issues, compares competitors and tracks how every issue evolves using persistent AI memory.

- **Firecrawl** collects permitted public reviews and product information.
- **NLP** cleans the text, scores sentiment and maps feedback to product themes.
- **Memento** stores issues, feedback themes, analyses and product decisions over time.
- **An LLM** summarises feedback and compares it with history to decide whether each issue is *emerging, persistent, worsening, improving, resolved* or *recurring*.

![Architecture](docs/images/architecture.png)

## The web platform (start here)

A full-stack app: **Next.js + TypeScript + Tailwind + shadcn-style UI + React Three Fiber + Motion + ECharts** on the frontend, **FastAPI + SQLite/PostgreSQL** on the backend. It has a warm editorial landing page with product-specific 3D models and glossy floating 3D reactions, and nine app pages: Overview, Product Explorer, Review Collection, AI Analyst, Trends & Sentiment, Competitors, Memento Memory, Reports and Settings. Details: [`docs/05_Web_Platform.md`](docs/05_Web_Platform.md).

**Requirements:** Python 3.10+, Node.js 20+.

**1. API keys.** Copy `.env.example` to `.env` in the project root and fill in:

```
FIRECRAWL_API_KEY=fc-...     # review collection from the web
GROQ_API_KEY=gsk_...         # AI Analyst and summaries (or OPENAI_ / ANTHROPIC_ / GEMINI_API_KEY)
```

Keys can also be entered later in **Settings**. They stay on the backend and are only ever shown masked.

**2. Backend.** In terminal 1, from the project folder (http://localhost:8000, API docs at `/docs`):

```
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

**3. Frontend.** In terminal 2, from the project folder (http://localhost:3000):

```
cd frontend
npm install
copy .env.example .env.local      (macOS/Linux: cp .env.example .env.local)
npm run build
npm start
```

`npm run build` + `npm start` is the fast production mode: every page opens instantly. `npm run dev` also works for editing code, but it compiles each page the first time you open it. Next time, only the two start commands are needed (`python -m uvicorn app.main:app --port 8000` and `npm start`). The `start-demo` / `start-dev` scripts and `docker compose up --build` (with PostgreSQL) do the same in one step.

**4. Use it with real data.** The app starts empty. Everything shown is computed from reviews you collect:

1. **Product Explorer → Add product.** Type the brand and model (e.g. "boAt Airdopes 141"). Collection starts automatically.
2. **Review Collection** shows the job live:
   - Firecrawl searches the web for public review pages (retailers, forums, review sites) and reads customer reviews from up to 12 permitted pages.
   - Every review is checked against the page text; invented extractions are discarded.
   - The job keeps going until it has the requested number of reviews (30 by default, if that many are public).
   - You can open the job to see every page checked and every review collected, with links to the source.
3. **Dashboard, Trends, Competitors, Memory, AI Analyst and Reports** then update from those reviews.
   - Trend periods adapt to the data: monthly when there are enough reviews, otherwise quarterly, half-yearly or yearly.

You can also **write your own review**: use the **Write a review** button on any product card. It is analysed instantly (sentiment and themes), labelled "Added manually", and included in every page. Reviews can also be imported from a CSV file on the Review Collection page.

A labelled demo dataset is optional: **Settings → Replace everything with demo data**, or `SEED_DEMO=1` in `.env`.

Requirement-by-requirement status: [`docs/06_Requirements_Checklist.md`](docs/06_Requirements_Checklist.md).

| Command | Where | Purpose |
|---|---|---|
| `pytest backend/tests` | repo root | backend tests (services, simulated Firecrawl/Groq, HTTP) |
| `npm test` | frontend | unit tests (vitest) |
| `npm run typecheck` | frontend | full TypeScript check |
| `python backend/scripts/export_snapshot.py` | repo root | refresh the landing-page demo snapshot |

## Core pipeline and CLI

The platform is built on the core Python package in `src/productreview_ai`, which also works on its own:

### Quick start (no API keys needed)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python run_demo.py                  # collect (synthetic) → process → analyse → evaluate → dashboard
streamlit run app/streamlit_app.py  # interactive dashboard
```

Or open `reports/dashboard.html` in any browser.

### Simple web application (v1)

```bash
python run_demo.py            # builds data, memory and web/index.html
python web/server.py          # open http://localhost:8000
```

A product-style website with a live analyzer. Paste reviews and they are run through the full Python pipeline (cleaning, hybrid sentiment, aspect extraction, trend classification against Memento, LLM summary). It also includes the dashboard, the memory timeline and the evaluation results. `web/index.html` also works on its own, opened from disk or hosted as a static page: the analyzer then uses an in-browser JavaScript port of the pipeline.

| Endpoint | Purpose |
|---|---|
| `GET /` | Website |
| `POST /api/analyze` | `{"product": "AuraBuds Pro", "reviews": ["...", "..."]}` → themes, statuses vs memory, AI summary, annotated reviews |
| `GET /api/health` | LLM provider, model and memory status |
| `GET /api/reports`, `GET /api/report/<product>/<period>` | Stored analyses |

The demo uses a **clearly labelled synthetic dataset** (three fictional earbuds over four months) with a known scenario, so every stage can be run and scored offline. For real data, see below.

### Using real data

1. Edit `config/settings.yaml`: your product, competitors, review-page URLs, search queries and feedback categories.
2. `cp .env.example .env` and add `FIRECRAWL_API_KEY` plus one LLM key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `GROQ_API_KEY`).
3. Remove `data/raw/sample_reviews.jsonl`, then run:

```bash
prai collect --live
prai process
prai analyze --reset-memory
prai dashboard
```

Run it on a schedule (weekly or monthly); Memento keeps the history between runs. Log product decisions so later analyses can relate trends to them:

```bash
prai decision --product "AuraBuds Pro" --aspect connectivity --text "Firmware 2.1 Bluetooth fix" --date 2026-09-20
```

### Results on the demo data

| Area | Result |
|---|---|
| Clean reviews | 1,295 of 1,386 (duplicates, too short and non-English removed) |
| Sentiment (hand-labelled, pos/neg) | 97.1 % accuracy |
| Aspect extraction (hand-labelled) | F1 0.962 |
| Trend status vs ground truth | 100 % of 18 checkpoints |
| Tests | 20 / 20 passing |

See `reports/evaluation.md` for details, and `docs/04_Dashboard_and_Final_Documentation.md` for limitations. The demo figures are optimistic; measure on a labelled sample of your own real reviews.

## Project deliverables

| # | Deliverable | Files |
|---|---|---|
| 1 | Product Feedback Requirements & System Design | `docs/01_Requirements_and_System_Design.(md/docx/pdf)` |
| 2 | Product Review Dataset & Processing Pipeline | `docs/02_...`, `src/productreview_ai/collection/`, `src/productreview_ai/nlp/`, `data/` |
| 3 | AI-Powered Feedback Intelligence Engine | `docs/03_...`, `src/productreview_ai/intelligence/`, `src/productreview_ai/memory/`, `reports/analysis_*.json` |
| 4 | Dashboard & Final Documentation | `docs/04_...`, `docs/05_Web_Platform.md`, `frontend/` + `backend/` (web platform), `reports/evaluation.md` |

## Repository layout

```
frontend/                     Next.js web platform (landing page + 9 app pages)
backend/                      FastAPI API, database, services, tests
docker-compose.yml            PostgreSQL + backend + frontend
config/settings.yaml          configuration (products, sources, taxonomy, thresholds, LLM, memory)
src/productreview_ai/
  collection/                 Firecrawl v2 client, markdown fallback parser, synthetic data
  nlp/                        cleaning, hybrid sentiment, aspect extraction, NMF topics, pipeline
  memory/memento.py           Memento knowledge-graph memory (SQLite or memento-mcp backend)
  intelligence/               trend classifier, LLM client, analyser, prompt templates
  evaluation/                 evaluation suite
  dashboard/                  static HTML dashboard and Markdown report
  cli.py                      `prai` command line
web/server.py, web/template.html  web application (Flask API + website)
app/streamlit_app.py          Streamlit dashboard
tests/                        pytest suite
docs/                         deliverable documents
reports/                      generated analyses, dashboard, evaluation
```

## Configuration notes

- **LLM:** `llm.provider: auto` uses the first key it finds; with no key, an offline template writer produces the same JSON so the app still runs. Every report records which provider wrote it.
- **Memory:** `memory.backend: sqlite` (default) or `memento_mcp`, which starts `npx -y @gannonh/memento-mcp`; that needs Node.js and Neo4j 5.13+ (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`).
- **Responsible scraping:** collect only public pages, respect each site's terms and robots.txt, and keep request volumes modest.

## Team

4 members. Fill in names and roles here.
