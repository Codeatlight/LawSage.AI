# **LawSage.AI**
**AI-assisted legal Q&A and document summarization**

![LawSage.AI Banner](frontend/static/assets/banner.png)

LawSage.AI is a Flask web app that helps people understand legal material. You can:

- **Chat** with a legal assistant about Indian law, answered by a locally run language model.
- **Upload a legal PDF** and get a concise summary of the whole document from Legal-Pegasus, a summarization model fine-tuned on legal text.

Every user has an account, and their chat history is saved.

> LawSage.AI provides general legal information, not legal advice.

![LawSage.AI screenshot 1](frontend/static/assets/ss1.png)

![LawSage.AI screenshot 2](frontend/static/assets/ss2.png)

![LawSage.AI screenshot 3](frontend/static/assets/ss3.png)

---

## Features

| Feature | How it works |
|---------|--------------|
| Legal Q&A chat | `/chat` sends your question to a Hugging Face causal LM with a legal-assistant system prompt. |
| Document summarization | `/summary` extracts the PDF text and summarizes it in 1,024-token chunks with [`nsi319/legal-pegasus`](https://huggingface.co/nsi319/legal-pegasus). |
| PDF extraction and OCR | pdfminer and pdfplumber read text and tables. Images inside a PDF go through Tesseract OCR (`pytesseract`). |
| Key clauses and timeline | The summary page pulls key sentences and dates out of the summary (`summarization.js`). |
| Accounts and chat history | Flask-Login sessions. Passwords are stored as salted hashes, and every Q&A pair is saved per user. |
| Model benchmarking | `backend/test_model_speed.py` times each chat model on the same prompt. |

**Not exposed in the UI yet:** `services/simplification/simplifier_service.py` simplifies legal language with [`MikaSie/LegalBERT_BART_fixed_V1`](https://huggingface.co/MikaSie/LegalBERT_BART_fixed_V1), but no route uses it.

## Models

**Summarization:** [`nsi319/legal-pegasus`](https://huggingface.co/nsi319/legal-pegasus) is fine-tuned on US SEC litigation releases. It summarizes Indian documents fluently, but can drift into US framing, for example turning rupee amounts into dollars or naming the wrong court. Check the summary against the document.

**Chat:** the project started with **Microsoft Phi-3.5-mini-instruct** (3.8B parameters) for chat. On CPU it was too slow for interactive use, so chat now defaults to **TinyLlama-1.1B-Chat**, a LLaMA-architecture model. Smaller models are available for even faster answers.

| `CHAT_MODEL` | Model | Notes |
|--------------|-------|-------|
| `tinyllama` (default) | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Best balance of speed and quality |
| `gpt2` | `gpt2` | Faster, basic answers |
| `distilgpt2` | `distilgpt2` | Fastest, basic answers |
| `phi3` | `microsoft/Phi-3.5-mini-instruct` | Highest quality, slowest |

`USE_FAST_CHAT_MODEL=false` switches chat to the original Phi-3.5 pipeline. Phi-3.5 is only loaded when this is set. Run `python backend/test_model_speed.py` to compare response times on your hardware. See [backend/README_CHAT_MODELS.md](backend/README_CHAT_MODELS.md) for details.

The first run downloads the models from Hugging Face. That's a few GB for TinyLlama plus Legal-Pegasus, and about 7.6 GB more for Phi-3.5 if enabled.

## Architecture

```text
Browser (HTML / CSS / JS templates)
        |
        v
Flask app (backend/app.py) -- Flask-Login, SQLAlchemy --> SQLite (default) or MySQL
        |
        +-- /chat, /api/chat --> models/fast_chat_model.py (TinyLlama / GPT-2 / DistilGPT-2 / Phi-3.5)
        |                      or models/legal_research_model.py (Phi-3.5, if USE_FAST_CHAT_MODEL=false)
        |
        +-- /upload ---------> services/document_processing/pdf_extractor.py (pdfminer, pdfplumber, Tesseract)
                               --> services/summarization/summarizer_service.py (Legal-Pegasus)
```

## Project structure

```text
LawSage.AI/
├── backend/
│   ├── app.py                      # Flask app, routes, DB models
│   ├── requirements.txt
│   ├── test_model_speed.py         # chat-model latency benchmark
│   ├── models/                     # chat models (fast models + Phi-3.5)
│   ├── services/
│   │   ├── document_processing/    # PDF text, table and OCR extraction
│   │   ├── summarization/          # Legal-Pegasus summarizer
│   │   ├── simplification/         # LegalBERT-BART simplifier (not wired to the UI yet)
│   │   └── research_assistant/
│   ├── migrations/                 # SQL fixes for older MySQL databases
│   └── utils/
├── frontend/
│   ├── templates/                  # Jinja pages: index, login, signup, chat, summary
│   └── static/                     # CSS, JS, images
├── sample_documents/               # fictional legal PDFs for testing summarization
├── tests/
├── sqlscript.sql
└── README.md
```

## Local setup

**Prerequisites**
- Python 3.11
- About 8 GB of free RAM for the default models (TinyLlama + Legal-Pegasus on CPU). Phi-3.5 needs considerably more.
- Optional: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), only for scanned or image-based PDFs. Text-based PDFs work without it.
- Optional: MySQL. By default the app uses a local SQLite file (`instance/lawsage.db`), so no database setup is needed.

**Windows (PowerShell)**
```powershell
git clone https://github.com/Codeatlight/LawSage.AI
cd LawSage.AI\backend
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
$env:SECRET_KEY = "change-me-to-a-long-random-string"
python app.py
```

**Linux / macOS**
```bash
git clone https://github.com/Codeatlight/LawSage.AI
cd LawSage.AI/backend
python -m venv env
source env/bin/activate
pip install -r requirements.txt
export SECRET_KEY="change-me-to-a-long-random-string"
python app.py
```

Open http://localhost:5000, register an account, then use **Legal Chat** or **Summarize**.
To try summarization, upload any PDF from [`sample_documents/`](sample_documents/README.md).

### Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `SECRET_KEY` | random per run | Signs login sessions. Set it so users stay logged in across restarts. |
| `DATABASE_URL` | `sqlite:///instance/lawsage.db` | SQLAlchemy URL, e.g. `mysql+pymysql://user:password@127.0.0.1:3306/lawsage` |
| `USE_FAST_CHAT_MODEL` | `true` | `false` uses the Phi-3.5 pipeline for chat |
| `CHAT_MODEL` | `tinyllama` | `tinyllama`, `gpt2`, `distilgpt2` or `phi3` |

Tables are created automatically on first start. `sqlscript.sql` and `backend/migrations/` only apply to MySQL databases created by older versions of the app.

## Deployment

LawSage.AI has been deployed on a Microsoft Azure virtual machine, running the same Flask app with CPU inference. A VM was used because the models need more memory than free PaaS tiers provide, and because OCR needs the Tesseract binary installed on the host.

## License

[MIT](LICENSE)
