# Accuracy tests

These tests compare LawSage's answers and summaries before and after the move from local models to a hosted model.

## Chat: 10 questions with known answers

[`legal_questions.json`](legal_questions.json) has 10 questions on Indian law, each with the correct answer and its source (for example: a cheque bounce notice is due within 30 days, Negotiable Instruments Act, 1881, s. 138). An answer passes when it states the key fact and does not state a known wrong figure. Every answer was also read by hand; the automatic score matched.

| Run | Model | Correct | Median time |
|---|---|---|---|
| [`tinyllama_chat.json`](results/tinyllama_chat.json) | TinyLlama-1.1B, on a laptop CPU | 1 / 10 | 39 s |
| [`groq-120b-instructions-v1_chat.json`](results/groq-120b-instructions-v1_chat.json) | gpt-oss-120b on Groq, first instructions | 9 / 10 | 1.0 s |
| [`groq-120b-instructions-v4_chat.json`](results/groq-120b-instructions-v4_chat.json) | gpt-oss-120b on Groq, every question asked 3 times | 21 / 30 (7, 7, 7) | 6.7 s |
| [`groq-120b-instructions-v5_chat.json`](results/groq-120b-instructions-v5_chat.json) | gpt-oss-120b on Groq, current instructions, every question asked 3 times | 21 / 30 (7, 7, 7) | 6.8 s |
| [`groq-120b-grounded-hand_chat.json`](results/groq-120b-grounded-hand_chat.json) | gpt-oss-120b, given the right sections, picked by hand | 29 / 30 (9, 10, 10); 30 / 30 by hand | 0.6 s |
| [`groq-120b-grounded-hybrid_chat.json`](results/groq-120b-grounded-hybrid_chat.json) | gpt-oss-120b, given the 8 sections the search found | 30 / 30 (10, 10, 10) | 0.6 s |

The instructions were changed between runs to stop the model inventing law names, and the score moved with them: the cheque-bounce questions were answered correctly in the first runs and wrongly in all three repeats of version 4. The current version scores the same as version 4: the three cheque-bounce questions fail in every run, always with the same wrong figures (notice within 15 days, complaint within 3 months, fine up to Rs 1 lakh), which suggests the model recalls the law as it stood before the 2002 amendment. With the text of sections 138 and 142 of the Negotiable Instruments Act given to it, the same three questions were answered correctly 9 times out of 9, each citing the right section. The sections were picked by hand for that test.

The search then had to find them itself, among 4,826 sections of 45 commonly used Acts: 860 Central Acts from the CC0 [open-laws](https://github.com/kanoonhq/open-laws) dataset, with the Bharatiya Nagarik Suraksha Sanhita, the Constitution and the Limitation Act's Schedule read from India Code's official PDFs. It combines word matching with matching by meaning (the `BAAI/bge-small-en-v1.5` embedding model, run locally). Word matching alone found the right section for 5 of the 10 questions; both together, over all Central Acts, 8; limited to the 45 Acts and sending 8 sections, 10. With those 8 sections the model answered 30 of 30 correctly. Read by hand, every answer named the right section; the one weakness was a loose explanation of when the cause of action arises for a cheque complaint (the deadline itself was right). Three answers cited section 138 although only section 142 was supplied; section 142 itself refers to section 138, so a citation check must count sections named in the supplied text.

The median time is higher in repeated runs because 30 questions in a few minutes reach the free tier's limit of 8,000 tokens a minute, and LawSage waits and retries. A single question takes about a second.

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
