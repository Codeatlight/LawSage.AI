"""Ask a small, fast model for the legal terms of a question, to search the Acts with.

People write "they took a child and want money to return him"; the Act says "kidnapping
for ransom". The glossary covers common wordings, but not every way of saying something, so
before searching LawSage asks GROQ_SEARCH_MODEL (by default qwen/qwen3.8-27b, which has its
own daily limit on Groq, separate from the model that answers) for the terms the relevant
sections would use. Its reply is only used for searching; the answer still comes from the
law text and the main model.

Without these words the search misses far more: for 72 new questions the right section was among
the first eight for 32, against 49 with them. So when the model is slow, over its limit (100 a day) or
unavailable, the backup model of services/llm.py is asked, which has a limit of its own. If that
fails too, `legal_terms()` returns None, the search goes ahead with the question alone, and the
page says so. Set GROQ_SEARCH_MODEL to an empty value to turn this step off.
"""
import logging
import os
import time

from services import llm

DEFAULT_SEARCH_MODEL = 'qwen/qwen3.8-27b'
TIMEOUT = 3          # seconds for each model; the answer must not wait long on this
MAX_CHARS = 300

PROMPT = """You turn a question about Indian law into a search query for the text of Indian Acts.
Write the legal terms and phrases the relevant sections would use, as in their headings (for example "dishonour of cheque", "criminal trespass", "maintenance of wife"), and name the Acts most likely to apply. For crimes, police and evidence use the Bharatiya Nyaya Sanhita, the Bharatiya Nagarik Suraksha Sanhita and the Bharatiya Sakshya Adhiniyam, not the IPC, CrPC or Evidence Act. For work, wages, gratuity, provident fund and maternity leave use the Code on Wages, the Industrial Relations Code, the Code on Social Security and the Occupational Safety, Health and Working Conditions Code; for income tax use the Income-tax Act, 2025.
Reply with one line of at most 30 words: no section numbers, no explanation.
Most questions people ask here are legal even when they do not sound it: money owed, a deposit, a job, a family matter, a neighbour, harassment, an accident, a purchase, tax or the government. Reply exactly NONE only when the question has nothing to do with rights, duties, disputes, crime or rules (a joke, a recipe, sport, homework); if in doubt, give the terms."""


def search_model():
    return os.getenv('GROQ_SEARCH_MODEL', DEFAULT_SEARCH_MODEL)


_resting = {}        # a model over its limit -> when it may be asked again


def _ask(model, question):
    kwargs = {'reasoning_effort': 'low'} if 'gpt-oss' in model else {}
    response = llm._client().with_options(timeout=TIMEOUT).chat.completions.create(
        model=model, temperature=0, max_completion_tokens=300, messages=[
            {'role': 'system', 'content': PROMPT},
            {'role': 'user', 'content': question}], **kwargs)
    return ' '.join((response.choices[0].message.content or '').split())


def legal_terms(question):
    """The legal terms for the question, '' if it is not about law, or None if no model could be
    asked (or this step is turned off)."""
    if not search_model():
        return None
    for model in dict.fromkeys(filter(None, (search_model(), llm.fallback_model()))):
        if time.monotonic() < _resting.get(model, 0):
            continue
        try:
            text = _ask(model, question)
        except Exception as e:      # any failure: the next model, or the question alone
            logging.info('Search terms skipped (%s): %s', model, type(e).__name__)
            if type(e).__name__ == 'RateLimitError':
                _resting[model] = time.monotonic() + llm._retry_after(e)
            continue
        if text:
            return '' if text.upper().startswith('NONE') else text[:MAX_CHARS]
    return None
