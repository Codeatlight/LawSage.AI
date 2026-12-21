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

PASSAGE_CHARS = 2200
# "Illustrations.\n(a) A deceives Z..." up to the next sub-section, Explanation or the end.
ILLUSTRATIONS = re.compile(r'\n?Illustrations?\.?\n.*?(?=\n\(\d+\) |\nExplanation|\Z)', re.S)


# A sub-section, proviso or Explanation starts on a new line.
PART = re.compile(r'\n(?=\(\d+[A-Z]?\) |Explanation\b|Provided\b)')
PENALTY = re.compile(r'shall be punish|shall be liable to')
OPENING_CHARS = 600
# What kind of answer a question wants, and the words of the parts of a section that give it:
# "how long do I have" wants the time limit, "how much" the amount or how it is worked out.
WANTS = [
    (re.compile(r'how long|how soon|how many (days|weeks|months|years)|time limit|deadline|last date|by when|within', re.I),
     re.compile(r'\b(days?|weeks?|months?|years?|period|elapsed|expiry|within)\b', re.I)),
    (re.compile(r'how much|what amount|calculat|compensation|\bfine\b|penalt|\brate\b|\bcost', re.I),
     re.compile(r'\u20b9|\brupees\b|per cent|calculat|multiplying|dividing|\bamount\b|\brate\b', re.I)),
]


def passage(text, question=''):
    """A section's text for the model. Long sections lose their illustrations first. If one is
    still too long, it keeps its opening, the parts that set a punishment, and then the parts
    that best fit the question (its words, and the time limit or amount it asks for), in the
    order of the Act, with [...] where something was left out."""
    if len(text) <= PASSAGE_CHARS:
        return text
    text = ILLUSTRATIONS.sub('', text)
    if len(text) <= PASSAGE_CHARS:
        return text
    parts = PART.split(text)
    if len(parts) == 1:
        return text[:PASSAGE_CHARS] + ' [... rest of section not shown]'
    asked = set(statutes.words(question))
    wants = [shows for asks, shows in WANTS if asks.search(question)]

    def fit(i):
        if PENALTY.search(parts[i]):
            return 100
        return 3 * sum(bool(shows.search(parts[i])) for shows in wants) + len(asked & set(statutes.words(parts[i])))

    opening = parts[0] if len(parts[0]) <= OPENING_CHARS else parts[0][:OPENING_CHARS] + ' [...]'
    room = PASSAGE_CHARS - len(opening)
    keep = {0}
    for i in sorted(range(1, len(parts)), key=lambda i: (-fit(i), i)):
        if fit(i) and len(parts[i]) + 1 <= room:
            keep.add(i)
            room -= len(parts[i]) + 1
    for i in range(1, len(parts)):        # fill what room is left in the Act's order
        if i not in keep and len(parts[i]) + 1 <= room:
            keep.add(i)
            room -= len(parts[i]) + 1
    out = [opening]
    for i in range(1, len(parts)):
        if i in keep:
            if i - 1 not in keep and out[-1] != '[...]':
                out.append('[...]')
            out.append(parts[i])
    if len(parts) - 1 not in keep:
        out.append('[...]')
    return '\n'.join(out)


def prompt_for(sections, have_library=True, question=''):
    if not have_library:          # index not built: answer as v2.0 did
        return SYSTEM_PROMPT
    if not sections:
        return SYSTEM_PROMPT + NO_PASSAGES
    law = '\n\n'.join(f"[{s['label']}]\n{passage(s['text'], question)}" for s in sections)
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
