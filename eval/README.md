# Accuracy tests

These tests compare LawSage's answers and summaries before and after the move from local models to a hosted model, and then with the text of the law in front of it.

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

| Run | Date | Correct | Right section among those sent (8; 12 in run 4) | Median time |
|---|---|---|---|---|
| [`groq-120b-fresh40-run1_chat.json`](results/groq-120b-fresh40-run1_chat.json) | 20 Dec 2026 | 30 / 40 | 28 / 40 | 0.9 s |
| [`groq-120b-fresh40-run2_chat.json`](results/groq-120b-fresh40-run2_chat.json) | 22 Dec 2026 | 35 / 40 | 38 / 40 | 2.2 s |
| [`groq-120b-fresh40-run3_chat.json`](results/groq-120b-fresh40-run3_chat.json) | 22 Dec 2026, v3.0 | 38 / 40; 37 / 40 by hand | 37 / 40 | 1.4 s |
| [`groq-120b-fresh40-run4_chat.json`](results/groq-120b-fresh40-run4_chat.json) | 23 Dec 2026, v3.0.2 | 39 / 40 | 38 / 40 | 1.3 s |

Every answer was read by hand. The automatic score matched in runs 1, 2 and 4; in run 3 it counted one wrong answer as right. What run 1 shows:
- The search is now the weak part. Of the 12 questions where it missed the section, 8 were answered wrongly; of the 28 where it found it, 26 were right. The misses are mostly questions whose words differ from the Act's: "theft" found theft by a clerk and snatching (ss. 304-306) instead of s. 303; "notice to end a tenancy" did not find s. 106 of the Transfer of Property Act; "WhatsApp chat" did not find "electronic record" (BSA s. 63).
- Without the section, the model falls back on memory, and its memory is often wrong: 30 days' notice for a monthly tenancy (it is 15), 12 years to sue after being thrown out of a house (it is 6 months, Specific Relief Act s. 6), 12 years for specific performance (it is 3). Only the last was flagged as unchecked in the app: the other two cited provisions that were among the sections supplied (or named in them), although those provisions do not say what the answer claimed.
- With the section, two answers were still wrong: the arbitration time limit (the long s. 34 was cut before sub-section (3), so the model never saw "three months") and the age for trying a child as an adult (it described the procedure but not the age of 16).

To fix next: better search for everyday wording, sending the right part of long sections, and stopping the model from giving a figure from memory when the search found nothing that answers the question.

Run 2 came after those fixes (the search below, the replaced Acts, the new small-model prompt and the long-section change). They were made from the questions run 1 missed, so from here on the 40 are no longer unseen. The small model gave terms for all 40 questions, and no answer cited a section that had not been supplied. The five wrong answers, read by hand (the automatic score matched again):
- The search missed the section for two questions. "Driving without a licence" got MV Act s. 182 (offences by a disqualified driver) instead of s. 181, and the answer gave s. 182's ₹10,000 fine instead of ₹5,000. "How long to sue a seller who backed out" did not get the Limitation Act's article 54. That answer still gave the right three years, from memory, in words that are not the Act's, so it is counted right.
- Two answers that were right in run 1 were wrong because of the long-section change (see "Long sections" below). From BNSS s. 173 only the first 600 characters of sub-section (1) were kept, which ends just before "signed within three days", so the model said the law sets no time limit. From BNSS s. 187 it kept sub-sections (5) and (6), which share more words with the question ((6) is an Executive Magistrate's seven days), and left out (2) and (3) with the fifteen-day limit, so the model answered 24 hours. This has since been fixed.
- Two answers were wrong although the right text was sent. For cheating over a phone sold online, BNS s. 318 was sent with sub-section (4) (seven years when the victim is made to hand over property), but the model chose cheating by personation (s. 319, five years) and said s. 318 stops at three. For a 17-year-old, it again described the procedure but not the conditions: aged 16 or more, and a heinous offence.

The median time rose from 0.9 s to 2.2 s, and 10 answers took over 6 s (the slowest 16 s), although the answers were not longer (median 895 characters, against 984). That was the test, not the app: a question used about 3,100 tokens, Groq's free tier allows 8,000 a minute, and this run sent one every 17 s, so the app had to wait for the limit. Asked 26 s apart, 12 questions took a median of 1.1 s (the slowest 3.1 s) with no waits.

Run 3 is the finished version: long sections are cut in a different way, the older Acts are up to date, and page numbers no longer land in the text (all below). It was run once, and nothing was changed because of it. Three answers that run 2 had wrong are right: the police complaint by email, police custody, and the 17-year-old, whose answer now gives the age of 16. The three wrong answers:
- "Driving without a licence" again got MV Act s. 182 instead of s. 181, and the answer again gave ₹10,000 instead of ₹5,000.
- "My employer says I cannot join a competitor for two years" lost its section when the library was brought up to date (with run 2's search terms, s. 27 of the Contract Act now comes ninth, just outside the eight). The model answered from memory that such a clause is "enforceable only if it is reasonable". Section 27 makes it void, and its one exception is for someone who sells the goodwill of a business. The automatic score counted this answer as right because the word "void" is in it.
- Cheating over a phone sold online: the same mistake as in run 2, with the right text sent.

None of the three warned the reader. The search also missed the section on the seller who backed out; that answer again gave the right three years from memory. Where the right section was sent, 36 of 37 answers were right.

At least six of the right answers carry a wrong detail:
- a broken protection order: "Section 498A of the Bharatiya Nyaya Sanhita". That is the number in the old Penal Code; in the BNS it is ss. 85 and 86.
- the seller who backed out: "Specific Relief Act, 1963, section 58". That is s. 58 of the Sale of Goods Act, which covers goods, not flats.
- the online seller: a web address for e-Daakhil that does not exist (complaints are filed at e-jagriti.gov.in since January 2025), and a limit of ₹1 crore for the District Commission. The Act still says ₹1 crore, but Rules made under it in 2021 lowered it to ₹50 lakh, and the library holds Acts only.
- the 17-year-old: "serious or heinous" offences. The Act says heinous only; "serious" is a lower class of offence in the same Act.
- the rent agreement: registration for "one year or more". The Act says more than one year.
- being thrown out of a house: words in quotation marks that are not the Act's, although the six months are right.

The first two passed the citation check (`citations.py`) because it compares the section number, not the Act.

Questions were asked 26 s apart, so none waited for Groq's limit: the slowest took 3.7 s, and a question used about 2,900 tokens.

Run 4 is v3.0.2: 12 sections instead of 8, notes on sections that mislead, and new instructions (see "Where answers still went wrong" below). A day's allowance on Groq's free tier was not enough to ask all 40 at once, so they were asked in three parts on one day: the first 15 of the list, then the 12 that looked most likely to go wrong (those an earlier run got wrong, those with a note, and those whose section the search puts far down or does not find), and in the evening the other 13, which were right in all three earlier runs. The text sent to the model was made in the same way for all 40. 39 answers are right. The search missed the section for two questions: driving without a licence, where a note names it, and the seller who backed out.

The three answers run 3 had wrong are right now. Two of them do not show that the method works: the notes on driving without a licence and on cheating were written because of these very questions. The third does. The search puts the section on non-compete clauses ninth, so with 12 sections it is sent.

The wrong answer is the 17-year-old. As in runs 1 and 2 it describes the procedure but not the conditions, aged 16 or more and a heinous offence, although the section was sent. Nothing warned the reader.

Right answers with a wrong detail:
- the seller who backed out: the three years are right, but the answer puts them in "Section 5" of the Limitation Act. They are in article 54 of its Schedule, which the search did not find. The page lists the section and the three years as not found in the law text.
- theft: it opens with the seven years for a clerk or servant and calls them the highest term before it gives the ordinary three years.
- the tenancy without a written agreement: the fifteen days are right, but the practical step is written for a tenant who wants to leave.
- giving or taking dowry: it says a shorter sentence is still at least six months. That is the rule for demanding dowry (section 4), not this one.
- someone using another person's password: "up to 3 years and/or a fine". The Act says prison and a fine.
- land occupied by someone else: the twelve years are right, but for the owner they run from the day the occupation becomes adverse (article 65), not from being put out (article 64).

Questions were asked 38 s apart; a question used about 4,000 tokens. The checks on the answers were run once more at the end, with the finished version.

## Search: everyday wording

[`check_search.py`](check_search.py) scores the search on its own, with no model and no requests: is one of the expected sections among the 8 sent to the model? Besides the 40 questions above there are two sets of 36, both in everyday words and with the expected sections checked against the library: [`search_questions.json`](search_questions.json), written before any change and used while making it, and [`search_test_questions.json`](search_test_questions.json), also written before any change and not used to write the glossary (four ways of adding the small model's terms were compared on it, so its later scores are slightly flattering).

What changed (`backend/services/statutes/`): a glossary adds the legal terms for common everyday words before searching ("WhatsApp chat" gets "electronic record", "rent agreement" gets "lease", "jail" gets "imprisonment"); a third ranking puts first the sections whose heading is in the question (BNS s. 303 "Theft" was losing to "Theft by clerk or servant"); and the closeness cut-off is judged on the user's own words, so the added terms do not make "my dog stole my sandwich" look like a legal question.

| Search | 40 fresh questions | 36 used while changing it | 36 not used for the glossary | 10 original | Off-topic questions given sections |
|---|---|---|---|---|---|
| Before (20 Dec 2026) | 28 | 21 | 14 | 9 | 1 of 21 |
| Glossary and headings | 37 | 32 | 16 | 9 | 1 of 21 |
| Glossary, headings and terms from a small model | not run yet | 33 | 31 | not run yet | 1 of 21 |

The glossary's gain on the first two sets overstates it: it was written after seeing which of those questions failed. The third set is the honest measure, and the glossary moved it only from 14 to 16 of 36. On new wording it still missed most questions whose words are not in the Act ("asking the parents for money to return him" for kidnapping for ransom; "what he said before he died" for a dying declaration), and three returned no sections at all because the question scored under the closeness cut-off (0.62). Lowering the cut-off is no fix: off-topic questions such as "Tell me a joke" (0.58) score as high.

So before searching, the chat now asks a small, fast model (`qwen/qwen3.8-27b` on Groq, `backend/services/statutes/terms.py`) for the legal terms of the question: "A gang took a child and is asking the parents for money" becomes "kidnapping, abduction, ransom, extortion, Bharatiya Nyaya Sanhita". The terms are added to the search, and a question with terms is searched even when its own words score under the cut-off (the model answers NONE for questions not about law, which it did for all 21 off-topic ones). The prompt was written once, before any of its results were seen; four ways of combining its terms with the search were then compared on the two sets of 36, and the best kept, so the 31 is slightly flattering. With it the third set went from 16 to 31 of 36.

What it costs and where it falls short:
- One extra request per question, from that model's own limit of 100 a day (the main model's daily tokens run out first, after about 65 questions, so it does not lower how many LawSage can answer). Across 93 requests the median time was 0.2 s; the slowest took 1.2 s.
- Groq refuses it after about 5 requests in quick succession. Then, or when it takes over 3 seconds, the search goes ahead without its terms: the answer is never held up.
- It wrongly answered NONE for 17 of 73 legal questions (among them sexual remarks at a bus stop, child custody, a hit-and-run, a builder's delay, maternity leave and a landlord keeping a deposit), which are then searched on their own words. The scores above include these misses. The prompt was then changed to answer NONE only when a question clearly has nothing to do with law (see the next section).
- The original 10 have not been run with it, and the fresh 40 only with its later prompt (run 2 of the chat test, below): the small model's 100 requests for the day were used by the two sets of 36 and the off-topic questions. A chat run with `run_eval.py` now uses one request of each model per question.

Also tried, and not kept: a cross-encoder re-ranker (`ms-marco-MiniLM-L-6-v2`; +2 on each tuning set for about 0.7 s more per question), the larger `BAAI/bge-base-en-v1.5` embedding model (26 of 36 on the tuning set against 32, and 15 minutes to embed the library against 4), and changes to how the rankings are weighted (no gain).

### Replaced Acts (21 Dec 2026)

Five Acts in the library had been repealed: the Industrial Disputes, Payment of Gratuity, Maternity Benefit and Employees' Provident Funds Acts (replaced by the four labour codes from 21 November 2025) and the Income-tax Act, 1961 (replaced by the Income-tax Act, 2025 from 1 April 2026). They were swapped for the four codes (India Code PDFs) and the Income-tax Act, 2025 (the Gazette of India copy, as enacted), giving 6,031 sections from 46 laws. The three questions that expected a section of a repealed Act now expect the same rule in the Code on Social Security (s. 53 gratuity, s. 60 maternity benefit, s. 68 dismissal during pregnancy). Scored again, with the small model's terms from the runs above (its prompt now also names the new Acts, but its daily limit was used up, so the new prompt is not scored yet):

| Search | 40 fresh questions | 36 used while changing it | 36 not used for the glossary | Off-topic questions given sections |
|---|---|---|---|---|
| Glossary and headings, new library | 37 | 32 | 14 | 0 of 21 |
| With terms from a small model, new library | 37 | 33 | 30 | 0 of 21 |
| With terms from the new prompt (below) | 38 (chat run 2) | not run yet | 32 | 0 of 21 |

The third set lost one: "Can the police search my house without a warrant?" now gets BNSS s. 186 (search by a police officer in charge) among the 8 but not the expected s. 185 or s. 103. The pregnancy question moved from the Maternity Benefit Act to the Code and is still found. Two chat answers checked by hand (maternity leave, gratuity) cited only sections of the Code on Social Security, all among those supplied; the gratuity answer's worked example divided monthly wages by 30 instead of the Code's 26, because that rule is near the end of s. 53, past the part of the section sent to the model.

The small model's prompt was then rewritten once, to name the new Acts and to answer NONE only when a question has nothing to do with rights, duties, disputes, crime or rules ("if in doubt, give the terms"), and run once on the third set and the 21 off-topic questions (57 requests). It answered NONE for none of the 36 legal questions (the old prompt: 17 of 73 across both sets) and for all 21 off-topic ones, and the search found the right section for 32 of 36, up from 30. Median time 0.28 s, slowest 1.6 s. Still missed: a dying declaration ("what he said before he died"), an interfaith marriage, abandoning a parent, and opposing a trade mark. The tuning set has not been run with the new prompt yet (the small model's daily limit); the fresh 40 was, in run 2 of the chat test: 38 of 40.

### Long sections: sending the part the question asks about

Sections run to 60,000 characters (a list of definitions, a table of tax rates), so eight of them do not fit in one request and long ones are cut (`passage()` in `backend/services/chat.py`). At first a long section kept its first 2,200 characters and any part that sets a punishment, so rules further down were lost: the 26-day rule for gratuity is the last paragraph of s. 53 of the Code on Social Security, and the three-month limit for challenging an arbitration award is s. 34(3), which run 1 of the fresh 40 missed.

A first change (21 Dec 2026) kept the opening, the punishments and the parts that share most words with the question. Run 2 of the fresh 40 showed that it lost other rules: it cut the opening at 600 characters, in the middle of a sentence for 376 of the 743 sections it applied to, and a long exception could push out the main rule by sharing more words with the question.

Now (22 Dec 2026) a long section is split into its sub-sections, clauses, provisos, Explanations and table rows, and keeps these until it reaches 3,000 characters (509 of the 6,104 sections are longer), or 1,000 for the last four of the eight sections:
1. the opening, and up to four punishments;
2. the start of the section, up to half the room, because the main rule is usually there;
3. up to four parts that give what the question asks for: a length of time or a date for "how long", an amount or how it is worked out for "how much";
4. up to four parts that share the most telling words with the question: a word found in few parts counts more, and "lease" matches "leases";
5. whatever else fits, from the start.

A clause always comes with the start of its sub-section, and the parts stay in the Act's order, with [...] where something was left out.

[`check_passages.py`](check_passages.py) checks this with no model and no requests: for 75 questions about long sections ([`passage_questions.json`](passage_questions.json)), is the wording that answers the question still in what is sent?

| What is kept of a long section | 12 used while writing it | 28 looked at while writing it | 25 checked once at the end | 10 answered by a table row |
|---|---|---|---|---|
| The first 2,200 characters and the punishments | 9 | 23 | 19 | 6 |
| 21 Dec: the opening, the punishments and the parts that share most words, up to 2,200 | 9 | 23 | 24 | 4 |
| Now, but up to 2,200 characters | 12 | 28 | 22 | 8 |
| Now, up to 3,000 characters (the first four sections) | 12 | 28 | 25 | 9 |

The third column is the fairest: those questions were written before the final version was run on them. There the longer limit matters as much as the choice of parts, and the 3,000 was chosen after seeing that column, so its 25 is slightly flattering. With 3,000 characters the two earlier ways keep 55 and 57 of the first 65. The last column was added with the Income-tax Act's tables (see "Bringing the Acts up to date") and used while making rows and dates count. Its one miss is TDS on buying a flat: the row says "transfer of any immovable property", and four other parts of a 40,000-character section share more words with the question.

The last four of the eight sections get only 1,000 characters because they are rarely the right one: over 93 questions (39 of the fresh 40, the gratuity question below and the last two sets here) the search finds the section for 78, and it is among the first four for 74. As the chat sends them, all 78 keep their answer, but the split was chosen on these same questions. A whole request is now about 5% shorter than with the 21 Dec version (12,700 characters on average against 13,300).

Asked again with the real model (22 Dec 2026, with run 2's search terms), 10 of the 11 fresh questions whose right section is now sent differently are right, against 8 in run 2. Police custody and the emailed police complaint are right again; the 17-year-old's answer still leaves out the age of 16 and the heinous offence, which were in the text sent. They were asked before the last four sections were cut to 1,000 characters. The right section reaches the model unchanged by that for all 11, but the rest of the prompt is shorter, so run 3 (above) is the test of the final version.

One more question, not among the 40, is still unreliable: gratuity for six years at Rs 30,000 a month. Fifteen days' wages are the monthly wages divided by 26, a rule in the last paragraph of a long section. It is now always sent, but the model sometimes divides by 30 all the same:

| What was sent | Right |
|---|---|
| The 21 Dec text | 3 of 3 |
| Up to 3,000 characters of all eight sections | 2 of 4 |
| The same, and an instruction to use the method the passage gives | 2 of 3 |
| The same, and more reasoning (`reasoning_effort` medium) | 1 of 2 |
| The final version (3,000 characters for the first four sections, 1,000 for the rest) | 3 of 3 |

That is too few to tell these apart. Neither the instruction nor the extra reasoning stopped the mistake, so neither is in the app. More reasoning also left the 17-year-old's answer wrong twice, and got the online cheating question right the one time it was asked. The other tries were refused: the day's 200,000 tokens were used up.

When no section matches, the model is now also told to give no section numbers and figures only when it is sure of them, saying they should be checked.

### Watermark letters

India Code prints "India Code" down each page in large grey letters, and reading the PDFs put them inside words ("Safedty", "right of ana employee"). They are now dropped when the PDFs are read (`not_watermark()` in `build.py`: grey characters larger than 20 points, exactly 9 per page on every India Code PDF). The cleaner text also let three section headings be found that had been missed (among them Article 326 of the Constitution, voting at 18), giving 6,034 sections. Search scores did not change.

### Page numbers and missing sections (22 Dec 2026)

Page numbers were read with the text and landed in the middle of sentences ("fifteen days 45 average pay"), and so did the Constitution's running heads ("104 THE CONSTITUTION OF INDIA (Part VI.—The States)"): 652 of the 6,034 sections had one or the other. `drop_page_number()` in `build.py` now drops them as each page is read. On the 1,173 pages of the nine India Code PDFs it removes exactly the page's own number, with its running head, and nothing else.

Comparing every section before and after showed what else depended on them. The running heads had been keeping the footnotes at the end of a page ("5. Ins. by s. 2, ibid.") apart from the first heading of the next one; without them 13 articles were lost, so a heading can no longer run past the end of a page. Checking the result against each PDF's own contents pages then turned up 53 sections that had never been found and sat inside the section before them:
- 30 articles of the Constitution, among them 325 (nobody is left off the electoral roll for religion, race, caste or sex), 338, 368 (amending the Constitution) and 370: headings of three lines, numbers with two letters (243ZA), or a footnote mark before the first word;
- 17 rows of the Limitation Act's Schedule, among them promissory notes, life insurance claims and appeals against an acquittal: they start with words the search for rows did not list ("On a", "Appeal from");
- ss. 217 (false information that makes a public servant act against someone) and 255 of the BNS, s. 39 of the Code on Wages (time limit for paying a bonus) and ss. 9, 49 and 131 of the Code on Social Security: their headings are misprinted in the official PDFs (`MISPRINTS` in `sources.py`).

Article 4 held a footnote instead of its text, and six articles that only say "Omitted" were taken for law. With these fixed the library has 6,081 sections, and none of these laws' sections in force is missing. Two sections of the Income-tax Act, 2025 (444 and 456, both penalties) were still part of the section before them; they have since been found too.

Scored again with the new library, every number in the tables above stays the same: 38 of the fresh 40, 33 and 32 of the two sets of 36 with the small model's terms, none of the 21 off-topic questions, and all 65 long-section answers kept. Ten everyday questions about the recovered sections, written before looking at any result, find their section 9 times without the small model's terms; before, none could.

### Sections that are not the law any more (22 Dec 2026)

A section stays in the sources after the Supreme Court has struck it down. The Constitution's PDF says so in a footnote at best, and the footnote can be missing or be cut with the rest of a long article: Article 368 was sent saying that no court may question an amendment. 152 sections now start with a note that says what does not apply, with the case or notification and the date (`NOTES` in `sources.py`):
- 30 articles of the Constitution: 370; the judicial appointments commission (124 to 124C, 127, 128, 217, 222, 224, 224A and 231); co-operative societies that are not multi-State (243ZH to 243ZT); and parts of 31C, 323A, 323B, 368 and 371D;
- struck down in full: s. 66A of the Information Technology Act (offensive messages), s. 87 of the Arbitration and Conciliation Act and s. 118 of the Indian Succession Act;
- struck down in part: "adult male" in s. 2(q) of the Domestic Violence Act, and the age limit of three months for an adopted child in s. 60(4) of the Code on Social Security;
- changed by Parliament in late 2025, with what the change means: s. 8(1)(j) of the Right to Information Act and s. 213 of the Indian Succession Act;
- never started for most people: Part III of the Insolvency and Bankruptcy Code (112 sections on people and partnerships) is in force only for those who guaranteed a company's debts, and the GST Act's appeal body for advance rulings (s. 101A) was never set up;
- wider than printed: s. 1 of the Consumer Protection Act and of the Real Estate Act still leave out Jammu and Kashmir, where both have applied since 31 October 2019.

The list comes from the footnotes of the Constitution's PDF and from rulings looked up one by one, so it is not a complete check of the 46 laws. The scores above stay the same with the notes. For eight everyday questions about these sections, written before looking at any result, the search finds the section 8 times with the small model's terms (7 without them), and the note is in what is sent each time. They have not been asked with the model that answers.

### Bringing the Acts up to date (22 Dec 2026)

37 of the 46 laws come from the open-laws dataset, most of whose text stops at about 2020, and the Income-tax Act, 2025 was read as it was passed. Every Act of Parliament from 2018 to 12 December 2026 was checked for changes to an Act in the library: 27 Acts change 19 of the 46. `changes.py` lists them, with the date each part came into force.

An Indian amending Act is a list of exact instructions ("In section 45, for the words "rules or regulations", the words "rules, regulations, directions or orders" shall be substituted"), so the build carries them out. It downloads each Act once from the Gazette of India, and `amend.py` finds the place and makes the change. Nothing is guessed: an instruction it cannot follow to the letter is left alone and printed. In the current build there are none. A changed section starts with a line such as "Last changed by the Finance Act, 2026, from 1 April 2026.", which the model sees and the search skips.

415 sections are changed, 56 of them new, and 37 are gone:

| Act | Changed or new | Among them |
|---|---|---|
| Income-tax Act, 2025 | 90 | return dates, late fees, shorter prison terms, tax collected at source |
| Central Goods and Services Tax Act, 2017 | 83 | s. 74A, the Appellate Tribunal |
| Insolvency and Bankruptcy Code, 2016 | 80 | pre-packaged insolvency for small businesses (ss. 54A to 54P) |
| Motor Vehicles Act, 1988 | 47 | a warning for a first minor offence, penalties in place of some fines |
| Juvenile Justice Act, 2015 | 28 | the District Magistrate, not the court, makes adoption orders |
| Trade Marks Act, 1999 and Copyright Act, 1957 | 24 and 19 | appeals go to the High Court; the Appellate Board is gone |
| Arbitration and Conciliation Act, 1996 | 14 | the Arbitration Council of India |
| Information Technology Act, 2000 | 10 | penalties |
| Constitution | 8 | the 107th Amendment, in force from 12 December 2026: women's reservation and the number of seats |
| Nine other Acts | 12 | probate no longer needed for a will (Succession Act), the personal-information exemption (Right to Information Act) |

Every changed section was then read next to the Gazette's instruction. That found mistakes the program could not see itself, such as a new clause put between a clause and its proviso, or old punishments left beside the new ones (s. 484 of the Income-tax Act). They are fixed, and `tests/test_amend.py` covers them. A few leftovers are Parliament's own: sections 74 and 75 of the Copyright Act still name the Appellate Board, because the 2021 Act removed only some of the mentions.

**Tables.** Tax slabs, TDS rates and return dates are tables in the Income-tax Act, and reading the page line by line mixed their columns. Each row is now one line ("4. | Sale of scrap. | Seller. | 2%"), all 536 sections are found, and 14 missing headings are back. For ten everyday questions answered by a table row, the answer reached the model in readable form for 3 before and 9 now.

**Tax questions.** No earlier set covered this Act, so [`tax_questions.json`](tax_questions.json) adds 37. Without the small model's terms, the search found the section for 19 of the first 25. The glossary then got the words people use (TDS, HRA, crypto, tax on selling a house), and it found all 25. Of 12 more, asked once after that, it found 11, and the twelfth after one more entry.

The other scores hardly moved. With the small model's terms:

| | Before (6,081 sections) | Now (6,104 sections) |
|---|---|---|
| 40 fresh questions | 38 | 37 |
| 36 used while changing the search | 33 | 33 |
| 36 not used for the glossary | 32 | 32 |
| 75 about long sections | 64 | 63 |
| Off-topic questions given sections | 0 of 21 | 0 of 21 |

Two questions slipped. One, on a non-compete clause, now has its section in ninth place, just outside the eight. The other, on job reservation for poor people from the general category, has it in sixteenth.

What the library still does not have:
- parts passed but not in force yet, left out on purpose: creditor-initiated insolvency (ss. 58A to 58K of the Code), what the Data Protection Act changes in the Information Technology Act, what the Mediation Act changes, three sections of the 2019 arbitration amendment, and one clause of the Finance Act, 2026 (from April 2027);
- the Schedules of the Income-tax Act, which hold many of the exemptions;
- State amendments, except where a section prints them (76 do).

Each starting date was checked against the government's notification, read in the Gazette or in the dataset's list of them, or against the amending Act where it sets the date itself. Four notifications could not be found, so these dates come from news reports and legal sites: the 107th Amendment (12 December 2026), the Finance Act, 2021's changes to the GST Act (1 January 2022), the changes of 2023 to the Trade Marks Act (1 August 2024) and the new wording of the Right to Information Act (November 2025).

### Where answers still went wrong, and what changed (23 Dec 2026)

After v3.0.1, LawSage was tried with questions made to mislead it: a false statement in the question, rules that are printed in an Act but not in force, questions that ask for court judgments or phone numbers, questions in Hindi and Hinglish, and documents that give orders to an AI. What came out of it, and what changed in v3.0.2:

- **The right section was not among the 8 sent.** [`harder_questions.json`](harder_questions.json) has 36 new everyday problems, each asked plainly and once more the way people type (Hindi, Hinglish, spelling mistakes, only keywords, a long story). With the small model's terms the right section was among the first 8 for 49 of the 72, and among the first 12 for 59, so the chat now sends 12. That makes a question about 40% longer (about 4,000 tokens instead of 2,900): Groq's free tier allows about 50 a day instead of 65.
- **Without the small model the search is much weaker** (32 of the 72 among the first 8, and 35 among the first 12). When it is slow or over its 100 requests a day, the fallback model now gives the terms, and if that fails too, the page says so.
- **The right section was sent, and it misled.** 27 sections now have a short note (`backend/services/statutes/notes.py`): the ten years for a hit-and-run death are not in force, GST registration for a shop starts at forty lakh rupees and not twenty, two rules on cheating are easily confused, a bounced cheque goes to the magistrate and not the police. A crime from before 1 July 2024 gets a note that the old Penal Code applies. The smaller model ignored three of five notes that stood beside their sections; at the end of the instructions it followed all five.
- **Court cases and phone numbers were made up when the question asked for them.** The model is told to name neither from memory. A case that is not in the law text is listed under the answer, and a phone number that is not on a list of official helplines is removed.
- **Reopened answers had lost their sources and warnings.** They are saved with the answer now.

The scores of the search with 12 sections, without and with the small model's terms:

| | Among the 12, without terms | Among the 12, with terms |
|---|---|---|
| 40 fresh questions | 38 | 38 |
| 36 used while changing the search | 33 | not run |
| 36 not used for the glossary | 17 | not run |
| 37 tax questions | 37 | not run |
| 72 harder questions | 35 | 59 |
| 75 about long sections | not run | 66; 64 of them keep their answer |

## Summaries: the 5 sample documents

Each PDF in [`sample_documents/`](../sample_documents) was summarized and the summary checked with [`services/fact_check.py`](../backend/services/fact_check.py) (amounts, currencies, dates, sections, Acts and courts) and by reading it against the document.

| Run | Model | Summaries with made-up content (by hand) | Unsupported facts found by the fact check |
|---|---|---|---|
| [`legal-pegasus_summaries.json`](results/legal-pegasus_summaries.json) | Legal-Pegasus, local | 5 / 5 | 9, in 3 summaries |
| [`groq-120b_summaries.json`](results/groq-120b_summaries.json) | gpt-oss-120b on Groq | 0 / 5 | 0 |

Two of the five Legal-Pegasus summaries invent a story without a single wrong amount, date or name (a "single mother" in the rent agreement; an NDA described as "not binding"), so the fact check does not catch them. It catches errors like "two million dollars" for a Rs 2,45,000 cheque. The numbers are those of the check in v3.0.2, which also looks at names, lengths of time and percentages; the check of v2.0 found 6 in the same 3 summaries.

## Running the tests

From the repository root, with `GROQ_API_KEY` in `backend/.env`:

```powershell
python eval\run_eval.py chat --label my-run --repeat 3
python eval\run_eval.py summaries --label my-run
python eval\run_eval.py regrade --label my-run   # score saved answers again after changing the rules
```

A chat run uses one request per question and about 4,000 tokens; a summary uses one to three requests. Groq's free tier allows 200,000 tokens a day for the main model, coming back at about 8,300 an hour, so a run of the fresh 40 uses most of a day's worth. Leave 38 s between questions (`--gap 38`): the limit of 8,000 tokens a minute makes faster runs wait.
