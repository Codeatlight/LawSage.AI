# Accuracy tests

These tests compare LawSage's answers and summaries before and after the move from local models to a hosted model.

## Chat: 10 questions with known answers

[`legal_questions.json`](legal_questions.json) has 10 questions on Indian law, each with the correct answer and its source (for example: a cheque bounce notice is due within 30 days, Negotiable Instruments Act, 1881, s. 138). An answer passes when it states the key fact and does not state a known wrong figure. Every answer was also read by hand; the automatic score matched.

| Run | Model | Correct | Median time |
|---|---|---|---|
| [`tinyllama_chat.json`](results/tinyllama_chat.json) | TinyLlama-1.1B, on a laptop CPU | 1 / 10 | 39 s |
| [`groq-120b-instructions-v1_chat.json`](results/groq-120b-instructions-v1_chat.json) | gpt-oss-120b on Groq, first instructions | 9 / 10 | 1.0 s |
| [`groq-120b-instructions-v4_chat.json`](results/groq-120b-instructions-v4_chat.json) | gpt-oss-120b on Groq, every question asked 3 times | 21 / 30 (7, 7, 7) | 6.7 s |

The instructions were changed between runs to stop the model inventing law names, and the score moved with them: the cheque-bounce questions were answered correctly in the first runs and wrongly in all three repeats of version 4. The version in `services/chat.py` now has not been measured yet, because Groq's free tier allows 100 requests a day and the tests used them up.

What the hosted model still gets wrong, read by hand:
- the time to file a cheque bounce complaint (said 3 months or 2 years; it is one month, s. 142);
- section numbers: for example s. 14(2) instead of s. 69 of the Consumer Protection Act, 2019, and "Section 5" instead of Article 19 of the Limitation Act;
- names of laws: it once said the Negotiable Instruments Act had become a "Banking and Negotiable Instruments Act, 2024", and expanded BNSS as a "Bail and Nondisclosure of Suspects Act".

## Summaries: the 5 sample documents

Each PDF in [`sample_documents/`](../sample_documents) was summarized and the summary checked with [`services/fact_check.py`](../backend/services/fact_check.py) (amounts, currencies, dates, sections, Acts and courts) and by reading it against the document.

| Run | Model | Summaries with made-up content (by hand) | Unsupported facts found by the fact check |
|---|---|---|---|
| [`legal-pegasus_summaries.json`](results/legal-pegasus_summaries.json) | Legal-Pegasus, local | 5 / 5 | 6, in 3 summaries |
| [`groq-120b_summaries.json`](results/groq-120b_summaries.json) | gpt-oss-120b on Groq | 0 / 5 | 0 |

Two of the five Legal-Pegasus summaries invent a story without a single wrong amount, date or name (a "single mother" in the rent agreement; an NDA described as "not binding"), so the fact check does not catch them. It catches errors like "two million dollars" for a Rs 2,45,000 cheque.

## Running the tests

From the repository root, with `GROQ_API_KEY` in `backend/.env`:

```powershell
python eval\run_eval.py chat --label my-run --repeat 3
python eval\run_eval.py summaries --label my-run
python eval\run_eval.py regrade --label my-run   # score saved answers again after changing the rules
```

A chat run uses one request per question; a summary uses one to three.
