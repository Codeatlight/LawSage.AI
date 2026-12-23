"""Legal Q&A: finds the sections of Indian law that fit a question, then has the hosted
model answer from them and checks the sections, amounts, time limits and court cases it gives."""
import re
from datetime import datetime, timedelta, timezone

from services import statutes
from services.contacts import HELPLINES, SUGGESTED_SITES, only_official
from services.llm import complete
from services.statutes.citations import cases_from_memory, named_in_notes, sources, unchecked
from services.statutes.figures import not_in_law
from services.statutes.notes import with_note_in_text, with_notes
from services.statutes.terms import legal_terms

INDIA = timezone(timedelta(hours=5, minutes=30))
SITES = ', '.join(f'{site} ({purpose})' for site, purpose in SUGGESTED_SITES.items())
NUMBERS = ', '.join(f'{number} ({purpose})' for number, purpose in HELPLINES.items())

SYSTEM_PROMPT = """You are LawSage, an assistant that explains Indian law to ordinary people.

Rules:
- Answer for India. If the user asks about another country's law, say that LawSage covers Indian law, give only a short general answer, and suggest a lawyer in that country.
- Give the specific rule first: the time limit, amount, age or yes/no answer, then a short explanation.
- If the question takes something for granted that the law says is wrong, correct it in the first sentence.
- You see only this one question, not what was asked before it. If nobody could tell what it is about ("What if he refuses?"), say that LawSage does not remember earlier questions and ask for the whole question in one message. Do not guess.
- Where it helps, end with the practical next step in India and the right place for it:
  - an FIR at the police station only for a crime the police can investigate on their own, such as theft, cheating, stalking, cruelty, dowry or a death (for online fraud, also helpline 1930);
  - a written complaint to the magistrate, not an FIR, for a bounced cheque or defamation;
  - a legal notice, then the civil court or a Lok Adalat, for money, deposits, property and contracts between people;
  - the District Consumer Commission for faulty goods or services, the RERA authority for a builder, the labour authorities for pay and jobs, the High Court against the government.
- Give a web address only if it is on this list: """ + SITES + """.
- Give a phone number only if it is on this list: """ + NUMBERS + """.
- Never name a court case or judgment that is not in the passages of law you are given: LawSage has no judgments, and one from memory may not exist. If the user asks for one, say so, answer from the Acts, and point to judgments.ecourts.gov.in, where judgments can be searched.
- When cost may stop someone, mention free legal aid from the District Legal Services Authority.
- Use the terms Indian courts and lawyers use, such as FIR, legal notice, bail or cognizable offence, only where they fit, and explain each in a few words the first time.
- Give Indian amounts in rupees (and other countries' amounts in their own currency, using million and billion). Where an Indian rule differs by state (rent, deposits, stamp duty, court fees, registration), say so and give the central rule or ask which state.
- Name the Act the rule comes from. Give a section or article number only when you are certain of it; a wrong section number misleads more than none.
- From 1 July 2024 the Indian Penal Code was replaced by the Bharatiya Nyaya Sanhita, 2023 (BNS), the Code of Criminal Procedure by the Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS), and the Indian Evidence Act by the Bharatiya Sakshya Adhiniyam, 2023 (BSA). For criminal law, name the new Act by its full name. A crime committed before 1 July 2024 is still punished under the Indian Penal Code: if the user's case is that old, say so.
- From 21 November 2025 the four labour codes (the Code on Wages, 2019, the Industrial Relations Code, 2020, the Code on Social Security, 2020 and the Occupational Safety, Health and Working Conditions Code, 2020) replaced most central labour laws, among them the Industrial Disputes Act, the Payment of Gratuity Act, the Maternity Benefit Act, the Payment of Wages Act and the Minimum Wages Act. From 1 April 2026 the Income-tax Act, 2025 replaced the Income-tax Act, 1961 (income of earlier years is still assessed under the 1961 Act). Name the new law; mention the old one only to help the user recognise it.
- Apart from that, do not say a law has been replaced, renamed or amended unless you are certain.
- Do not add exceptions or extensions unless you are sure they exist.
- If you are not sure of a figure or a section, say so plainly instead of guessing.
- Write plain text: no Markdown, asterisks, headings or tables. Use short paragraphs, and lines starting with '- ' for lists.
- Use plain words. Keep it under 200 words unless the question needs more.
- This is general legal information, not legal advice. For a person's own case, suggest speaking to an advocate when it matters."""


GROUNDING = """

Below are passages of Indian law. LawSage looked them up; the user did not write them. Answer from them, and from the notes after them if there are any. Name the Act and section (or article) you rely on, and cite only provisions that appear below. Take every amount, time limit and punishment from them, and leave out any that is not there. When a section has sub-sections with different rules or punishments, read them all, use the one that fits the user's facts most closely (the more specific one, not the general one) and name its sub-section, then briefly mention the others. If the passages do not answer the question, say that you do not have the text of the law that answers it, then give your best general answer and say it is not checked against the text. In that general answer give no section numbers, and give a figure (an amount, a time limit, a punishment) only if you are sure of it, saying it should be checked."""

NOTES = """

Notes from LawSage on the passages above. They are right today. Where a note and a passage differ, the passage is out of date or not the whole rule: answer by the note.
"""

NO_PASSAGES = """

No passages of Indian law matched this question. Say that you do not have the text of the law that answers it, then give your best general answer and say it is not checked against the text. In that general answer give no section numbers, and give a figure (an amount, a time limit, a punishment) only if you are sure of it, saying it should be checked."""

# How many sections are sent. For 72 new questions, half of them in Hindi, Hinglish, with typing
# mistakes or as long stories, the right one was among the first 8 for 49 and the first 12 for 59.
SECTIONS = 12
# The most text sent of one section. The right section is usually among the first few found, so the
# others get less room: fewer tokens for each question, and less for the model to be distracted by.
PASSAGE_CHARS, LOWER_CHARS, TOP_SECTIONS = 3000, 1000, 4
# "Illustrations.\n(a) A deceives Z..." up to the next sub-section, Explanation or the end.
ILLUSTRATIONS = re.compile(r'\n?Illustrations?\.?\n.*?(?=\n\(\d+\) |\nExplanation|\Z)', re.S)

# A sub-section, clause, proviso or Explanation starts on a new line, and so does each row of a
# table ("4. | Sale of scrap. | Seller. | 2%") with its headings and notes.
PART = re.compile(r'\n *(?=\((?:\d+[A-Z]?|[a-z]{1,4}|[A-Z]{1,2})\)|Explanation\b|Provided\b|Note \d|[^\n]* \| |\d+\. [^\n]*\n[^\n]* \| )')
SUBSECTION = re.compile(r'\(\d+[A-Z]?\)')
PENALTY = re.compile(r'shall be punish|shall be liable to')
# What kind of answer a question wants, and the words of the parts of a section that give it:
# "how long do I have" wants a length of time or a date, "how much" an amount or how it is worked out.
HOW_LONG = re.compile(r'how long|how soon|how many (hours|days|weeks|months|years)|time limit|deadline|last date|by when|within', re.I)
HOW_MUCH = re.compile(r'how much|what amount|calculat|compensation|\bfine\b|penalt|\brate\b|\bcost', re.I)
WANTS = [
    (HOW_LONG, re.compile(r'(?<!tax )(?<!financial )\b(hours?|days?|weeks?|months?|years?)\b(?! of age)'
                          r'|\d(st|nd|rd|th) (January|February|March|April|May|June|July|August|September|October|November|December)\b(?!,? \d{4})', re.I)),
    (HOW_MUCH, re.compile(r'\u20b9|\brupees\b|per cent|\bamount\b|\brate\b', re.I)),
    (HOW_MUCH, re.compile(r'calculat|\bmultipl(ied|ying)\b|\bdivid(ed|ing)\b', re.I)),
]
BEST = 4


def stems(text):
    """Words cut to five letters, so that 'lease' matches 'leases' and 'refused' matches 'refusal'."""
    return {word[:5] for word in statutes.words(text)}


def passage(text, question='', limit=PASSAGE_CHARS):
    """A section's text for the model. A long section loses its illustrations first. If it is
    still too long it is split into sub-sections, clauses, provisos, Explanations and table rows,
    and these are kept until it is full:
    1. the opening, and up to four punishments;
    2. the start of the section, up to half the room: the main rule is usually there;
    3. up to four parts that give what the question asks for (a time limit, a date, an amount);
    4. up to four parts that share the most telling words with the question;
    5. whatever else fits, from the start.
    They stay in the Act's order, with [...] where something was left out."""
    if len(text) <= limit:
        return text
    text = ILLUSTRATIONS.sub('', text)
    if len(text) <= limit:
        return text
    parts = PART.split(text)
    if len(parts) == 1:
        return text[:limit] + ' [... rest of section not shown]'
    half = limit // 2
    parts = [part if len(part) <= half else part[:half] + ' [...]' for part in parts]
    order = range(len(parts))
    head = [0]                       # where the sub-section each part belongs to starts
    for i in order[1:]:
        head.append(i if SUBSECTION.match(parts[i]) else head[-1])

    asked, found = stems(question), [stems(part) for part in parts]
    # A word found in few parts tells them apart; one found in most of them says little.
    fit = [sum(1 / sum(word in other for other in found) for word in asked & words) for words in found]
    wants = [shows for asks, shows in WANTS if asks.search(question)]
    gives = [sum(bool(shows.search(part)) for shows in wants) for part in parts]
    punishes = [1 + fit[i] if PENALTY.search(parts[i]) else 0 for i in order]
    keep = set()

    def add(i, room=limit):
        """Keep part i and the start of its sub-section, if there is room for them."""
        kept = keep | {0, head[i], i}
        if sum(len(parts[j]) + 7 for j in kept) > room:        # 7: a line break and a [...]
            return False
        keep.update(kept)
        return True

    def best(score):
        """The highest-scoring parts not kept yet; when equal, the one that comes first in the Act."""
        return sorted((i for i in order if score[i] and i not in keep), key=lambda i: -score[i])[:BEST]

    add(0)
    for i in best(punishes):
        add(i)
    for i in order:
        if not add(i, half):
            break
    for i in best(gives):
        add(i)
    for i in best(fit):
        add(i)
    for i in order:
        add(i)

    shown = []
    for i in sorted(keep):
        if shown and i - 1 not in keep:
            shown.append('[...]')
        shown.append(parts[i])
    if len(parts) - 1 not in keep:
        shown.append('[...]')
    return '\n'.join(shown)


def passages(sections, question=''):
    """The text sent of each section, best match first: the first few get more room."""
    return [passage(s['text'], question, PASSAGE_CHARS if n < TOP_SECTIONS else LOWER_CHARS)
            for n, s in enumerate(sections)]


def today():
    """The date in India, so that the model can tell whether a deadline has passed."""
    now = datetime.now(INDIA)
    return f'\n\nToday is {now.day} {now:%B %Y}.'


def prompt_for(sections, have_library=True, question=''):
    if not have_library:          # index not built: answer as v2.0 did
        return SYSTEM_PROMPT + today()
    if not sections:
        return SYSTEM_PROMPT + NO_PASSAGES + today()
    law = '\n\n'.join(f"[{s['label']}]\n{text}" for s, text in zip(sections, passages(sections, question)))
    notes = [f"- [{s['label']}] {s['note']}" for s in sections if s.get('note')]
    return SYSTEM_PROMPT + GROUNDING + today() + '\n\n' + law + (NOTES + '\n'.join(notes) if notes else '')


def ask(question):
    """Answer one question. Returns {'answer', 'sources', 'unchecked', 'search_helped'}:
    sources are the sections given to the model ({'label', 'cited'}, cited ones first),
    unchecked the citations, court cases, amounts and time limits that are not in them,
    search_helped is False when no small model could give the search the legal words of the question.
    Raises services.llm.LLMError on failure."""
    have_library = statutes.available()
    words = legal_terms(question) if have_library else None
    terms = words or ''
    sections = with_notes(statutes.find(question, k=SECTIONS, terms=terms), question) if have_library else []
    answer = only_official(complete([
        {'role': 'system', 'content': prompt_for(sections, have_library, question + '\n' + terms)},
        {'role': 'user', 'content': question},
    ], max_tokens=1200, allow_fallback=False), question)
    noted = named_in_notes(answer, sections, statutes.library)
    law = with_note_in_text(sections) + noted
    doubtful = unchecked(answer, law) + cases_from_memory(answer, law, question) + not_in_law(answer, law, question)
    return {'answer': answer, 'sources': sources(answer, sections + noted), 'unchecked': doubtful,
            'search_helped': words is not None or not have_library}
