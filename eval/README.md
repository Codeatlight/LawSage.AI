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

## Chat: 40 fresh questions

The search above was tuned on the same 10 questions it was scored on, so [`fresh_questions.json`](fresh_questions.json) adds 40 new ones, written before any tuning, in the words people use ("Someone threatened to kill me", "Does a rent agreement need to be registered?"). They cover 24 Acts: the new criminal codes, evidence, RTI, marriage and divorce, motor vehicles, cyber crime, dowry and domestic violence, tenancy and property, contracts, arbitration, the Constitution, juvenile justice and consumer complaints. Each expected answer was taken from the text of the section in LawSage's library, and each question lists that section, so the test scores two things: whether the answer is right, and whether the search handed the model the right section.

| Run | Date | Correct | Right section among the 8 sent | Median time |
|---|---|---|---|---|
| [`groq-120b-fresh40-run1_chat.json`](results/groq-120b-fresh40-run1_chat.json) | 20 Dec 2026 | 30 / 40 | 28 / 40 | 0.9 s |

Every answer was read by hand; the automatic score matched. What the run shows:
- The search is now the weak part. Of the 12 questions where it missed the section, 8 were answered wrongly; of the 28 where it found it, 26 were right. The misses are mostly questions whose words differ from the Act's: "theft" found theft by a clerk and snatching (ss. 304-306) instead of s. 303; "notice to end a tenancy" did not find s. 106 of the Transfer of Property Act; "WhatsApp chat" did not find "electronic record" (BSA s. 63).
- Without the section, the model falls back on memory, and its memory is often wrong: 30 days' notice for a monthly tenancy (it is 15), 12 years to sue after being thrown out of a house (it is 6 months, Specific Relief Act s. 6), 12 years for specific performance (it is 3). Only the last was flagged as unchecked in the app: the other two cited provisions that were among the sections supplied (or named in them), although those provisions do not say what the answer claimed.
- With the section, two answers were still wrong: the arbitration time limit (the long s. 34 was cut before sub-section (3), so the model never saw "three months") and the age for trying a child as an adult (it described the procedure but not the age of 16).

To fix next: better search for everyday wording, sending the right part of long sections, and stopping the model from giving a figure from memory when the search found nothing that answers the question. Runs 2 and 3 are on later days, to see how much the answers vary.

## Search: everyday wording

[`check_search.py`](check_search.py) scores the search on its own, with no model and no requests: is one of the expected sections among the 8 sent to the model? Besides the 40 questions above there are two sets of 36, both in everyday words and with the expected sections checked against the library: [`search_questions.json`](search_questions.json), written before any change and used while making it, and [`search_test_questions.json`](search_test_questions.json), also written before any change but scored only once, at the end.

What changed (`backend/services/statutes/`): a glossary adds the legal terms for common everyday words before searching ("WhatsApp chat" gets "electronic record", "rent agreement" gets "lease", "jail" gets "imprisonment"); a third ranking puts first the sections whose heading is in the question (BNS s. 303 "Theft" was losing to "Theft by clerk or servant"); and the closeness cut-off is judged on the user's own words, so the added terms do not make "my dog stole my sandwich" look like a legal question.

| Search | 40 fresh questions | 36 used while changing it | 36 scored once at the end | 10 original | Off-topic questions given sections |
|---|---|---|---|---|---|
| Before (20 Dec 2026) | 28 | 21 | 14 | 9 | 1 of 21 |
| Glossary and headings | 37 | 32 | 16 | 9 | 1 of 21 |
| Glossary, headings and terms from a small model | not run yet | 33 | 31 | not run yet | 1 of 21 |

The glossary's gain on the first two sets overstates it: it was written after seeing which of those questions failed. The third set is the honest measure, and the glossary moved it only from 14 to 16 of 36. On new wording it still missed most questions whose words are not in the Act ("asking the parents for money to return him" for kidnapping for ransom; "what he said before he died" for a dying declaration), and three returned no sections at all because the question scored under the closeness cut-off (0.62). Lowering the cut-off is no fix: off-topic questions such as "Tell me a joke" (0.58) score as high.

So before searching, the chat now asks a small, fast model (`qwen/qwen3.8-27b` on Groq, `backend/services/statutes/terms.py`) for the legal terms of the question: "A gang took a child and is asking the parents for money" becomes "kidnapping, abduction, ransom, extortion, Bharatiya Nyaya Sanhita". The terms are added to the search, and a question with terms is searched even when its own words score under the cut-off (the model answers NONE for questions not about law, which it did for all 21 off-topic ones). The prompt was written once, before any of its results were seen; four ways of combining its terms with the search were then compared on the two sets of 36, and the best kept, so the 31 is slightly flattering. With it the third set went from 16 to 31 of 36.

What it costs and where it falls short:
- One extra request per question, from that model's own limit of 100 a day (the same as the main model's, so it does not lower how many questions LawSage can answer). Across 93 requests the median time was 0.2 s; the slowest took 1.2 s.
- Groq refuses it after about 5 requests in quick succession. Then, or when it takes over 3 seconds, the search goes ahead without its terms: the answer is never held up.
- It wrongly answered NONE for 17 of 73 legal questions (among them sexual remarks at a bus stop, child custody, a hit-and-run, a builder's delay, maternity leave and a landlord keeping a deposit), which are then searched on their own words. The scores above include these misses. The prompt was then changed to answer NONE only when a question clearly has nothing to do with law (see the next section).
- The fresh 40 and the original 10 have not been run with it yet: the small model's 100 requests for the day were used by the two sets of 36 and the off-topic questions. A chat run with `run_eval.py` now uses one request of each model per question.

Also tried, and not kept: a cross-encoder re-ranker (`ms-marco-MiniLM-L-6-v2`; +2 on each tuning set for about 0.7 s more per question), the larger `BAAI/bge-base-en-v1.5` embedding model (26 of 36 on the tuning set against 32, and 15 minutes to embed the library against 4), and changes to how the rankings are weighted (no gain).

### Replaced Acts (21 Dec 2026)

Five Acts in the library had been repealed: the Industrial Disputes, Payment of Gratuity, Maternity Benefit and Employees' Provident Funds Acts (replaced by the four labour codes from 21 November 2025) and the Income-tax Act, 1961 (replaced by the Income-tax Act, 2025 from 1 April 2026). They were swapped for the four codes (India Code PDFs) and the Income-tax Act, 2025 (the Gazette of India copy, as enacted), giving 6,031 sections from 47 Acts. The three questions that expected a section of a repealed Act now expect the same rule in the Code on Social Security (s. 53 gratuity, s. 60 maternity benefit, s. 68 dismissal during pregnancy). Scored again, with the small model's terms from the runs above (its prompt now also names the new Acts, but its daily limit was used up, so the new prompt is not scored yet):

| Search | 40 fresh questions | 36 used while changing it | 36 scored once at the end | Off-topic questions given sections |
|---|---|---|---|---|
| Glossary and headings, new library | 37 | 32 | 14 | 0 of 21 |
| With terms from a small model, new library | 37 | 33 | 30 | 0 of 21 |
| With terms from the new prompt (below) | not run yet | not run yet | 32 | 0 of 21 |

The third set lost one: "Can the police search my house without a warrant?" now gets BNSS s. 186 (search by a police officer in charge) among the 8 but not the expected s. 185 or s. 103. The pregnancy question moved from the Maternity Benefit Act to the Code and is still found. Two chat answers checked by hand (maternity leave, gratuity) cited only sections of the Code on Social Security, all among those supplied; the gratuity answer's worked example divided monthly wages by 30 instead of the Code's 26, because that rule is near the end of s. 53, past the part of the section sent to the model.

The small model's prompt was then rewritten once, to name the new Acts and to answer NONE only when a question has nothing to do with rights, duties, disputes, crime or rules ("if in doubt, give the terms"), and run once on the third set and the 21 off-topic questions (57 requests). It answered NONE for none of the 36 legal questions (the old prompt: 17 of 73 across both sets) and for all 21 off-topic ones, and the search found the right section for 32 of 36, up from 30. Median time 0.28 s, slowest 1.6 s. Still missed: a dying declaration ("what he said before he died"), an interfaith marriage, abandoning a parent, and opposing a trade mark. The fresh 40 and the tuning set have not been run with the new prompt yet (the small model's daily limit).

### Long sections: sending the part the question asks about

Each section sent to the model is cut to about 2,200 characters, and 782 of the 6,034 are longer. Until now a long section kept its opening and any part that sets a punishment, so rules further down were lost: the 26-day rule for gratuity is the last paragraph of s. 53 (character 4,698 of 4,749), and the three-month limit for challenging an arbitration award is s. 34(3), which run 1 of the fresh 40 missed. Now a long section is split into its sub-sections, provisos and Explanations, and after the opening and any punishment it keeps the parts that best fit the question: the words it shares with the question (and the search terms), and, for "how long" questions, the parts about days, months and periods, and for "how much" questions, the parts about amounts and how they are calculated. The parts stay in the Act's order, with [...] where something was left out (`passage()` in `backend/services/chat.py`).

Asked again with the real models: the gratuity answer now works its example out with the Code's divide-by-26 rule, and the arbitration answer gives three months plus up to 30 days under s. 34(3); both cite only sections that were supplied. When no section matches, the model is now also told to give no section numbers and figures only when it is sure of them, saying they should be checked.

### Watermark letters

India Code prints "India Code" down each page in large grey letters, and reading the PDFs put them inside words ("Safedty", "right of ana employee"). They are now dropped when the PDFs are read (`not_watermark()` in `build.py`: grey characters larger than 20 points, exactly 9 per page on every India Code PDF). The cleaner text also let three section headings be found that had been missed (among them Article 326 of the Constitution, voting at 18), giving 6,034 sections. Search scores did not change.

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
