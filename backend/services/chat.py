"""Legal Q&A: finds the sections of Indian law that fit a question, then has the hosted
model answer from them and checks the sections it cites."""
import re

from services import statutes
from services.llm import complete
from services.statutes.citations import sources, unchecked
from services.statutes.terms import legal_terms

SYSTEM_PROMPT = """You are LawSage, an assistant that explains Indian law to ordinary people.

Rules:
- Answer for India. If the user asks about another country's law, say that LawSage covers Indian law, give only a short general answer, and suggest a lawyer in that country.
- Give the specific rule first: the time limit, amount, age or yes/no answer, then a short explanation.
- Where it helps, end with the practical next step in India and where to take it: a legal notice, an FIR at the police station (or the cyber crime portal cybercrime.gov.in and helpline 1930 for online fraud), the magistrate, the District Consumer Commission, the RERA authority, the labour authorities, a Lok Adalat, or the High Court.
- When cost may stop someone, mention free legal aid from the District Legal Services Authority.
- Use the terms Indian courts and lawyers use, such as FIR, legal notice, bail or cognizable offence, only where they fit, and explain each in a few words the first time.
- Give Indian amounts in rupees (and other countries' amounts in their own currency, using million and billion). Where an Indian rule differs by state (rent, stamp duty, court fees, registration), say so and give the central rule or ask which state.
- Name the Act the rule comes from. Give a section or article number only when you are certain of it; a wrong section number misleads more than none.
- From 1 July 2024 the Indian Penal Code was replaced by the Bharatiya Nyaya Sanhita, 2023 (BNS), the Code of Criminal Procedure by the Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS), and the Indian Evidence Act by the Bharatiya Sakshya Adhiniyam, 2023 (BSA). For criminal law, name the new Act by its full name.
- From 21 November 2025 the four labour codes (the Code on Wages, 2019, the Industrial Relations Code, 2020, the Code on Social Security, 2020 and the Occupational Safety, Health and Working Conditions Code, 2020) replaced most central labour laws, among them the Industrial Disputes Act, the Payment of Gratuity Act, the Maternity Benefit Act, the Payment of Wages Act and the Minimum Wages Act. From 1 April 2026 the Income-tax Act, 2025 replaced the Income-tax Act, 1961 (income of earlier years is still assessed under the 1961 Act). Name the new law; mention the old one only to help the user recognise it.
- Apart from that, do not say a law has been replaced, renamed or amended unless you are certain.
- Do not add exceptions or extensions unless you are sure they exist.
- If you are not sure of a figure or a section, say so plainly instead of guessing.
- Write plain text: no Markdown, asterisks, headings or tables. Use short paragraphs, and lines starting with '- ' for lists.
- Use plain words. Keep it under 200 words unless the question needs more.
- This is general legal information, not legal advice. For a person's own case, suggest speaking to an advocate when it matters."""


GROUNDING = """

Below are passages of Indian law. LawSage looked them up; the user did not write them. Answer from them. Name the Act and section (or article) you rely on, and cite only provisions that appear below. When a section has sub-sections with different rules or punishments, read them all, use the one that fits the user's facts most closely (the more specific one, not the general one) and name its sub-section, then briefly mention the others. If the passages do not answer the question, say that you do not have the text of the law that answers it, then give your best general answer and say it is not checked against the text. In that general answer give no section numbers, and give a figure (an amount, a time limit, a punishment) only if you are sure of it, saying it should be checked."""

NO_PASSAGES = """

No passages of Indian law matched this question. Say that you do not have the text of the law that answers it, then give your best general answer and say it is not checked against the text. In that general answer give no section numbers, and give a figure (an amount, a time limit, a punishment) only if you are sure of it, saying it should be checked."""

# The most text sent of one section. The right section is nearly always among the first few found
# (the first four for 74 of 78 test questions), so the others get less room: fewer tokens for each
# question, and less for the model to be distracted by.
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


def prompt_for(sections, have_library=True, question=''):
    if not have_library:          # index not built: answer as v2.0 did
        return SYSTEM_PROMPT
    if not sections:
        return SYSTEM_PROMPT + NO_PASSAGES
    law = '\n\n'.join(f"[{s['label']}]\n{text}" for s, text in zip(sections, passages(sections, question)))
    return SYSTEM_PROMPT + GROUNDING + '\n\n' + law


def ask(question):
    """Answer one question. Returns {'answer', 'sources', 'unchecked'}:
    sources are the sections given to the model ({'label', 'cited'}, cited ones first),
    unchecked the citations that are not among them.
    Raises services.llm.LLMError on failure."""
    have_library = statutes.available()
    terms = legal_terms(question) if have_library else ''
    sections = statutes.find(question, terms=terms) if have_library else []
    answer = complete([
        {'role': 'system', 'content': prompt_for(sections, have_library, question + '\n' + terms)},
        {'role': 'user', 'content': question},
    ], max_tokens=1200, allow_fallback=False)
    return {'answer': answer, 'sources': sources(answer, sections), 'unchecked': unchecked(answer, sections)}
