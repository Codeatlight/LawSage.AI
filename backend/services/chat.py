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

Below are passages of Indian law. LawSage looked them up; the user did not write them. Answer from them. Name the Act and section (or article) you rely on, and cite only provisions that appear below. When a section has sub-sections with different rules or punishments, read them all, use the one that fits the user's facts most closely (the more specific one, not the general one) and name its sub-section, then briefly mention the others. If the passages do not answer the question, say that you do not have the text of the law that answers it, then give your best general answer and say it is not checked against the text."""

NO_PASSAGES = """

No passages of Indian law matched this question. Say that you do not have the text of the law that answers it, then give your best general answer and say it is not checked against the text."""

PASSAGE_CHARS = 2200
# "Illustrations.\n(a) A deceives Z..." up to the next sub-section, Explanation or the end.
ILLUSTRATIONS = re.compile(r'\n?Illustrations?\.?\n.*?(?=\n\(\d+\) |\nExplanation|\Z)', re.S)


def passage(text):
    """A section's text for the model. Long sections lose their illustrations first. If one is
    still too long, it keeps its opening and the sub-sections that set a punishment, so the
    penalty is never the part that is cut."""
    if len(text) <= PASSAGE_CHARS:
        return text
    text = ILLUSTRATIONS.sub('', text)
    if len(text) <= PASSAGE_CHARS:
        return text
    parts = re.split(r'\n(?=\(\d+[A-Z]?\) )', text)
    penalties = [p for p in parts[1:] if re.search(r'shall be punish|shall be liable to', p)]
    room = PASSAGE_CHARS - sum(len(p) + 1 for p in penalties)
    if penalties and room >= 600:
        return '\n'.join([parts[0][:room] + ' [...]'] + penalties)
    return text[:PASSAGE_CHARS] + ' [... rest of section not shown]'


def prompt_for(sections, have_library=True):
    if not have_library:          # index not built: answer as v2.0 did
        return SYSTEM_PROMPT
    if not sections:
        return SYSTEM_PROMPT + NO_PASSAGES
    law = '\n\n'.join(f"[{s['label']}]\n{passage(s['text'])}" for s in sections)
    return SYSTEM_PROMPT + GROUNDING + '\n\n' + law


def ask(question):
    """Answer one question. Returns {'answer', 'sources', 'unchecked'}:
    sources are the sections given to the model ({'label', 'cited'}, cited ones first),
    unchecked the citations that are not among them.
    Raises services.llm.LLMError on failure."""
    have_library = statutes.available()
    sections = statutes.find(question, terms=legal_terms(question)) if have_library else []
    answer = complete([
        {'role': 'system', 'content': prompt_for(sections, have_library)},
        {'role': 'user', 'content': question},
    ], max_tokens=1200, allow_fallback=False)
    return {'answer': answer, 'sources': sources(answer, sections), 'unchecked': unchecked(answer, sections)}
