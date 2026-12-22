# **LawSage.AI**
**AI-assisted legal Q&A and document summarization**

![LawSage home page](docs/screenshots/home.jpg)

LawSage.AI is a Flask web app that helps people understand legal material. You can:

- **Ask questions** about Indian law and get an answer in a second or two, naming the Act it comes from.
- **Upload a legal PDF** and get a plain-English summary, with every amount, date, section, Act and court in it checked against the document.

Answers and summaries come from `gpt-oss-120b`, an open-weight model, served by [Groq](https://groq.com). Every user has an account, and their questions are saved.

> LawSage.AI provides general legal information, not legal advice.

**Document summary:** the summary, facts found in the document, key clauses, a timeline of every date, and the original text page by page.

![Document summary](docs/screenshots/summary.jpg)

The summary is real output, written by the fallback model (`gpt-oss-20b`) and checked against the document. The document is `sample_documents/04_legal_notice_cheque_dishonour.pdf`.

---

## Features

| Feature | How it works |
|---------|--------------|
| Legal Q&A chat | `/chat` sends the question to the model with instructions to answer for Indian law, name the Act, give a section number only when certain, and say when it is unsure (`services/chat.py`). |
| Document summarization | `/upload` extracts the PDF text and asks the model for a summary that uses only facts from the document. Long documents are summarized in parts and combined (`services/summarization/summarizer_service.py`). |
| Fact check | Every amount, currency, date, section, Act and court in a summary is looked up in the document (`services/fact_check.py`). If any is missing, the model rewrites the summary once; anything still missing is listed under the summary. |
| PDF extraction and OCR | pdfminer and pdfplumber read text and tables. Images inside a PDF go through Tesseract OCR (`pytesseract`). |
| Key clauses, facts and timeline | The summary page picks out key sentences, rupee amounts, sections cited and every date in the document (`summarization.js`), and shows the original text page by page. |
| Accounts and history | Flask-Login sessions. Passwords are stored as salted hashes, and every question and answer is saved per user under **Your questions**. |
| Clear failures | If the model can't answer (rate limit, rejected key, retired model, no connection), the page says which. Groq's free tier allows 100 requests and 200,000 tokens a day per model, which is about 65 chat answers. When that is used up, summaries move to a smaller fallback model (still fact-checked); chat says the limit is reached rather than give a less reliable answer. |

## Accuracy: before and after

LawSage first ran its own models on the server's CPU: TinyLlama-1.1B for chat and Legal-Pegasus for summaries (v1.0). Version 2.0 moved both to a hosted model, gpt-oss-120b, which answered legal questions from memory. Version 3.0 gives that model the text of the law first. The tests and every answer are in [`eval/`](eval/README.md).

| | v1.0: local models | v2.0: hosted model | v3.0: hosted model with the text of the law |
|---|---|---|---|
| 10 questions with known answers | 1 / 10 | 7 to 9 / 10, varying between runs | 10 / 10 in each of three runs, with an earlier build (19 Dec 2026) |
| 40 questions in everyday words | not run | not run | 37 / 40 with the finished version (22 Dec 2026), up from 30 / 40 (20 Dec 2026) after fixes made from the ones it missed |
| Time per answer (median) | 39 s on a 16-thread laptop, about 70 s on the Azure VM | about 1 s; up to 7 s when Groq is busy | 1.4 s, the slowest of the 40 3.7 s; longer when questions come faster than Groq's free tier allows |
| Summaries of the 5 sample documents with made-up content (read by hand) | 5 / 5 | 0 / 5 | as v2.0 |
| Made-up facts the fact check finds in those summaries | 6, in 3 summaries | 0 | as v2.0 |
| Memory the app uses | about 6 GB | about 100 MB | about 320 MB, with the law library loaded |

Examples of what the local models got wrong: TinyLlama said a cheque bounce notice is due in 90 days (it is 30) and that a contract signed by a minor is valid (it is void). Legal-Pegasus, trained on US filings, turned a Rs 2,45,000 cheque into "over two million dollars" and invented a referral to the High Court of Rajasthan.

**What still goes wrong.** None of the 3 wrong answers warned the reader. For driving without a licence, the search found the rule for disqualified drivers, so the answer said ₹10,000 instead of ₹5,000. For a clause that stops an employee joining a competitor, it did not find the section, and the model answered from memory that a reasonable one is valid; section 27 of the Contract Act makes it void. For someone cheated over a phone sold online, the model had the right text and picked the wrong rule from it: five years instead of seven. A right answer can also carry a wrong detail: at least six did, among them a web address that does not exist and two sections put under the wrong Act. The check on cited sections compares only the section number, so it misses a wrong Act, and it cannot catch a wrong reading of the right section. The library holds Acts only, not State laws, court judgments or the Rules made under an Act: for the District Consumer Commission it gives the Act's limit of ₹1 crore, which Rules of 2021 changed to ₹50 lakh. The fact check for summaries covers amounts, currencies, dates, sections, Acts and courts: a summary that misstates who did what, with no wrong number in it, passes. Always check answers against the Act and the document.

## Design

The home page is built around the stamp paper Indian agreements are printed on: it opens the headline "Read the paper first". The app pages (chat, summary, sign-in) share one quiet layout: a sidebar, white cards on a blue-grey ground, navy for actions, and a single blue for dates on the timeline. Type is Zodiak for headings and Hanken Grotesk for text, loaded from Fontshare and Google Fonts.

Photographs come from Wikimedia Commons under CC0, public-domain or CC BY-SA 4.0 licences; see [frontend/static/assets/photos/CREDITS.md](frontend/static/assets/photos/CREDITS.md).

## Architecture

```text
Browser (HTML / CSS / JS templates)
        |
        v
Flask app (backend/app.py) -- Flask-Login, SQLAlchemy --> SQLite (default) or MySQL
        |
        +-- /chat, /api/chat --> services/chat.py --------------------+
        |                                                            +--> services/llm.py --> Groq API (gpt-oss-120b, fallback gpt-oss-20b)
        +-- /upload ---------> services/document_processing/        |
                               pdf_extractor.py (pdfminer, pdfplumber, Tesseract)
                               --> services/summarization/summarizer_service.py --+
                               --> services/fact_check.py (summary vs document)
```

## Project structure

```text
LawSage.AI/
├── backend/
│   ├── app.py                      # Flask app, routes, DB models
│   ├── requirements.txt
│   ├── .env.example                # copy to .env and add your Groq key
│   ├── services/
│   │   ├── llm.py                  # Groq client: model choice, fallback, clear errors
│   │   ├── chat.py                 # legal Q&A: instructions, and what is sent of each section
│   │   ├── statutes/               # the law library: builds it, brings Acts up to date, searches it, checks citations
│   │   ├── fact_check.py           # checks a summary against its document
│   │   ├── summarization/          # document summaries
│   │   └── document_processing/    # PDF text, table and OCR extraction
│   └── migrations/                 # SQL fixes for older MySQL databases
├── frontend/
│   ├── templates/                  # Jinja pages: index, login, signup, chat, summary (+ app_base, auth_base layouts)
│   └── static/                     # site.css (home), app.css (app pages), JS, photos with CREDITS.md
├── eval/                           # accuracy test: questions, runner, results
├── sample_documents/               # fictional legal PDFs for testing summarization
├── tests/
├── sqlscript.sql
└── README.md
```

## Local setup

**Prerequisites**
- Python 3.11 (3.10 works)
- A free Groq API key from [console.groq.com](https://console.groq.com/keys)
- Optional: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), only for scanned or image-based PDFs. Text-based PDFs work without it.
- Optional: MySQL. By default the app uses a local SQLite file (`instance/lawsage.db`), so no database setup is needed.

**Windows (PowerShell)**
```powershell
git clone https://github.com/Codeatlight/LawSage.AI
cd LawSage.AI\backend
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env        # then put your Groq key in .env
python -m services.statutes.build  # once: downloads the law text and builds the search index (~10 min)
python app.py
```

**Linux / macOS**
```bash
git clone https://github.com/Codeatlight/LawSage.AI
cd LawSage.AI/backend
python -m venv env
source env/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your Groq key in .env
python -m services.statutes.build  # once: downloads the law text and builds the search index (~10 min)
python app.py
```

`python app.py` serves the app with [Waitress](https://docs.pylonsproject.org/projects/waitress/), a production server, on port 5000. For development with Flask's debugger and tracebacks, set `FLASK_DEBUG=1`; it then listens only on `127.0.0.1`, because the debugger can run code.

Open http://localhost:5000, create an account, then use **Ask** or **Summarize**.
To try summarization, upload any PDF from [`sample_documents/`](sample_documents/README.md).

### Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `SECRET_KEY` | random per run | Signs login sessions. Set it so users stay logged in across restarts. |
| `DATABASE_URL` | `sqlite:///instance/lawsage.db` | SQLAlchemy URL, e.g. `mysql+pymysql://user:password@127.0.0.1:3306/lawsage` |
| `GROQ_API_KEY` | none | Required. Your Groq key; keep it in `backend/.env`, which is never committed. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model for answers and summaries. Change it here if Groq retires the model. |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Writes summaries when the main model's daily limit is reached. |
| `GROQ_SEARCH_MODEL` | `qwen/qwen3.8-27b` | Turns each chat question into the legal terms the Acts use, for the law search. Skipped if it is slow (over 3 s) or over its limit. Set it empty to turn it off. |
| `MAX_UPLOAD_MB` | `10` | Largest PDF accepted |
| `HOST` / `PORT` | `0.0.0.0` / `5000` | Address the server listens on |
| `FLASK_DEBUG` | unset | `1` runs Flask's debugger on `127.0.0.1` (never on a public server) |

Uploaded PDFs are deleted as soon as their text is read, so no user's documents stay on the server. The extracted text is sent to Groq to write the summary.

### Law text

Chat answers come from the text of 47 Acts that people ask about most (6,104 sections): for each question LawSage finds the 8 closest sections (by keywords, by meaning and by section heading, after adding the legal terms for the question: from a glossary of everyday words such as "rent agreement" or "WhatsApp chat", and from a small, fast model, `GROQ_SEARCH_MODEL`; see `services/statutes/`), gives them to the model, and checks the number of every section the answer cites against them. The law text is not stored in this repository; `python -m services.statutes.build` downloads one copy into `backend/law_data/` from:

- [kanoonhq/open-laws](https://huggingface.co/datasets/kanoonhq/open-laws) (CC0 1.0), the text of India's Central Acts as published on India Code. Most of this copy stops at about 2020; what Parliament has changed since is added from the Gazette;
- [India Code](https://www.indiacode.nic.in/), Legislative Department, Government of India: the official PDFs of the Bharatiya Nyaya Sanhita, 2023, the Bharatiya Nagarik Suraksha Sanhita, 2023, the Bharatiya Sakshya Adhiniyam, 2023, the Constitution of India and the Limitation Act, 1963 (for its Schedule of time limits), and the four labour codes: the Code on Wages, 2019, the Industrial Relations Code, 2020, the Code on Social Security, 2020 and the Occupational Safety, Health and Working Conditions Code, 2020;
- the [Gazette of India](https://egazette.gov.in/): the Income-tax Act, 2025, which India Code does not have yet, and the 27 Acts of Parliament that have changed the library's Acts since (up to 12 December 2026). Its website leaves out a certificate that Linux needs, so each of these files is checked by its SHA-256 (`GAZETTE_SHA256` in `services/statutes/sources.py`).

The Gazette prints headings in the margin and tax rates in tables, so `services/statutes/gazette.py` reads the page layout: all 536 sections of the Income-tax Act are found, and each table row is one line. The amending Acts are exact instructions ("for the words "x", the words "y" shall be substituted"), and `services/statutes/amend.py` carries them out. 415 sections are changed or new, and each says which Act last changed it and since when. Parts that are not in force yet are left out. To add a later Act, list it in `services/statutes/changes.py`, with the SHA-256 of its file in `sources.py`, and build again. How this was checked is in [`eval/README.md`](eval/README.md).

The labour codes replaced the Industrial Disputes, Payment of Gratuity, Maternity Benefit and Employees' Provident Funds Acts from 21 November 2025, and the Income-tax Act, 2025 replaced the 1961 Act from 1 April 2026, so those old Acts are left out (`REPLACED` in `services/statutes/sources.py`).

152 sections start with a note that they do not apply, in full or in part: the Supreme Court struck them down, Parliament changed them, or they never started for most people (`NOTES` in the same file).

Without the index the app still runs and answers as v2.0 did, without the law text.

Tables are created automatically on first start. `sqlscript.sql` and `backend/migrations/` only apply to MySQL databases created by older versions of the app.

## Tests

```powershell
cd backend
pip install pytest
python -m pytest ..\tests -q
```

The 109 tests run offline in a few seconds: the model is replaced by stubs. They cover signup and login (duplicate accounts, password rules, safe redirects after login, logout), chat (history, per-user privacy, prompt limits, error messages when the model fails), uploads (every page read, files deleted afterwards, type and size limits), the PDF extractor, the fact check, the summary rewrite, the fallback model, the law search and citation check, the reading of the Gazette's pages and tables, and bringing an older Act up to date.

To measure accuracy against the real model (uses about 15 requests of your Groq allowance per run):

```powershell
python eval\run_eval.py chat --label my-run
python eval\run_eval.py summaries --label my-run
```

To check only the law search, and whether long sections keep the part that answers a question, with no requests (from `backend/`, after building the index):

```powershell
python ..\eval\check_search.py search_questions.json fresh_questions.json tax_questions.json
python ..\eval\check_passages.py
```

## Deployment

LawSage.AI runs on a Microsoft Azure virtual machine (Ubuntu) under systemd, served by Waitress. Tesseract is installed on the VM for OCR. With the model hosted by Groq, the VM only runs the web app and PDF reading.

To update the VM to the latest code:

```bash
cd ~/projects/LawSage.AI && git pull
backend/env/bin/pip install -r backend/requirements.txt
cd backend && env/bin/python -m services.statutes.build   # when the law sources change
sudo systemctl restart lawsage
```

The service reads `GROQ_API_KEY` and `SECRET_KEY` from an environment file only root can read; [`deploy/lawsage.service`](deploy/lawsage.service) is an example unit. To update the VM, paste [`deploy/update_vm.sh`](deploy/update_vm.sh) into the Azure portal's Run command: it pulls the branch, installs packages, runs the tests, builds the law library when the code that builds it has changed (about 30 minutes the first time), restarts the app and checks it answers, and goes back to the previous version if anything fails.

## Versions

Each version is tagged, so the code can be browsed exactly as it was (on GitHub: **Tags**, or `git checkout v1.0`).

| Version | What changed |
|---------|--------------|
| [v3.0.1](https://github.com/Codeatlight/LawSage.AI/tree/v3.0.1) | The law library can be built on Linux too. The Gazette's website leaves out a certificate that Windows finds by itself and Linux does not, so v3.0 stopped there; each Gazette file is now checked by its SHA-256. The library and the answers are the same. |
| [v3.0](https://github.com/Codeatlight/LawSage.AI/tree/v3.0) | Chat answers grounded in the text of Indian law: 47 Acts (6,104 sections, including the new criminal codes, the four labour codes and the Income-tax Act, 2025) from official sources, brought up to date with 27 later Acts of Parliament, searched by keywords, meaning and section heading, with a glossary and a small model turning everyday words into legal terms; the number of every section an answer cites is checked against the text supplied. On 40 test questions in everyday words, correct answers rose from 30 to 37 while it was being built. The search finds the right section for 37 of them, up from 28, and for 32 of another 36, up from 14. |
| [v2.0](https://github.com/Codeatlight/LawSage.AI/tree/v2.0) | Answers and summaries from `gpt-oss-120b` on Groq instead of models on the server's CPU; a fact check of every summary against its document; accuracy tests in [`eval/`](eval/README.md). Correct answers on the test questions rose from 1/10 to 7–9/10, answers take about 1 s instead of 39 s, and the server needs about 100 MB instead of 6 GB. |
| [v1.0](https://github.com/Codeatlight/LawSage.AI/tree/v1.0) | Models run on the server's own CPU: TinyLlama-1.1B for chat and Legal-Pegasus for summaries, on an Azure VM. Redesigned interface, accounts, OCR and 25 tests. |

Next: State laws (rent, stamp duty), the Rules made under the Acts, the Income-tax Act's Schedules (many of the exemptions) and court judgments, which the library does not cover yet; and a citation check that compares the Act as well as the section number.

## License

[MIT](LICENSE)
