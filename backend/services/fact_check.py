"""Check a generated summary against the document it came from.

A summary model can write facts that are not in the document: a different amount, dollars
instead of rupees, a court the case never went to, another person, a date or section that does
not appear. This module finds the amounts, lengths of time, percentages, dates, sections, Acts,
courts, names and other numbers a summary mentions and reports the ones the document does not
have. It cannot tell whether they are put together rightly: when a summary swaps the rent and
the deposit, both amounts are still in the document.
"""
import re
from datetime import date

from services.statutes.citations import citations, plain
from services.statutes.figures import all_figures, figures, numbers

MONTHS = 'jan feb mar apr may jun jul aug sep oct nov dec'.split()
_MONTH = (r'(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?'
          r'|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)')
# The page finds dates in the same ways for its timeline: keep findDates() in
# frontend/static/js/summarization.js in step (tests/test_dates.py runs the same examples through both).
_DAY_MONTH_YEAR = re.compile(rf'\b(\d{{1,2}})\s?(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?[\s,./-]*{_MONTH}\b[\s,./-]*(\d{{4}})\b', re.I)
_DAY_MONTH_SHORT_YEAR = re.compile(rf"\b(\d{{1,2}})[/.-]{_MONTH}[/.-](\d{{2}})\b", re.I)
_MONTH_DAY_YEAR = re.compile(rf'\b{_MONTH}\.?\s+(\d{{1,2}})\s?(?:st|nd|rd|th)?[\s,.-]+(\d{{4}})\b', re.I)
_NUMBERS_ONLY = re.compile(r'(?:(?<![\d/.-])|(?<=\d{4}-))(\d{1,2})\s?[/.-]\s?(\d{1,2})\s?[/.-]\s?(\d{4})\b')
_NUMBERS_SHORT_YEAR = re.compile(r'(?<![\d/.-])(\d{2})([/.-])(\d{2})\2(\d{2})(?![/.-]?\d)')
_YEAR_FIRST = re.compile(r'(?<![\d/.-])(\d{4})([/.-])(\d{2})\2(\d{2})(?![/.-]?\d)')
# "clause 03.04.25" is a number in a list, not a date.
_LIST_NUMBER = re.compile(r'\b(?:clauses?|paras?|paragraphs?|sections?|rules?|articles?|items?|nos?\.?|version)\s*$', re.I)

FOREIGN_RE = re.compile(r'\$|\bdollars?\b|\busd\b|\beuros?\b|€|£|\bpounds? sterling\b', re.I)
RUPEES_RE = re.compile(r'₹|\brs\b|\binr\b|\brupees?\b', re.I)
PERCENT_RE = re.compile(r'(\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)?) ?(?:%|per ?cent(?:um)?\b)', re.I)
NOT_PLACES = {'the', 'a', 'this', 'that', 'said', 'hon', 'honble', 'ble', 'learned', 'before', 'by', 'to', 'of', 'in'}
COURT_RE = re.compile(
    rf"\b(supreme court|(?:(?!(?:{'|'.join(sorted(NOT_PLACES))}) )[a-z]+ )?high court(?: of (?:judicature at )?[a-z]+)?"
    r"|district court|sessions court|consumer (?:commission|forum)|tribunal)\b", re.I)
# "the Indian Contract Act, 1872", or without the year
ACT_RE = re.compile(r"\b((?:[A-Z][A-Za-z\u2019'-]*\s+(?:(?:of|and|the|for|to|on|in)\s+)*)+Act)\b(?:,?\s+(\d{4})\b)?")
_NOT_PART_OF_AN_ACT = set('the this that these said an any each both every under in and its it is see as per by if no such same '
                          'new old present principal parent relevant applicable above amending amended central state'.split())

_NAMES = re.compile(r"[A-Z][\w\u2019'-]*(?:\.?\s+[A-Z][\w\u2019'-]*)*")
# Words a summary may write with a capital though the document does not have them.
_NOT_NAMES = set('''the a an it its this that these those he she they his her their there if in on at by for from with under
    and or but both each either neither no not any all only also after before when while where which who as to of upon
    until unless because since during between within without however additionally finally overall further otherwise
    act section sections article articles clause clauses rule rules schedule court courts high supreme district sessions
    bench tribunal state states government india indian republic union central centre english hindi rs inr rupees rupee
    mr mrs ms dr smt shri sri adv advocate justice honourable hon limited ltd private pvt company llp
    employer employee landlord tenant lessor lessee licensor licensee buyer seller vendor purchaser lender borrower
    guarantor party parties plaintiff defendant petitioner respondent appellant complainant accused client sender
    recipient drawer payee agreement contract notice order judgment document deed will lease licence license effective date
    monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september
    october november december sept'''.split())


def dates(text):
    """The dates in a text, as {((day, month, year), the words used)}."""
    found = set()

    def add(d, m, y, match):
        y = y if y > 99 else 2000 + y if y < 50 else 1900 + y
        if m > 12 >= d:                       # 04/25/2025, the American order
            d, m = m, d
        try:
            date(y, m, d)
        except ValueError:                    # 31 February
            return
        if 1800 <= y < 2200:
            found.add(((d, m, y), match[0]))

    def month(name):
        return MONTHS.index(name[:3].lower()) + 1

    for rx in (_DAY_MONTH_YEAR, _DAY_MONTH_SHORT_YEAR):
        for m in rx.finditer(text):
            add(int(m[1]), month(m[2]), int(m[3]), m)
    for m in _MONTH_DAY_YEAR.finditer(text):
        add(int(m[2]), month(m[1]), int(m[3]), m)
    for m in _NUMBERS_ONLY.finditer(text):
        add(int(m[1]), int(m[2]), int(m[3]), m)
    for m in _NUMBERS_SHORT_YEAR.finditer(text):
        if not _LIST_NUMBER.search(text[max(0, m.start() - 14):m.start()]):
            add(int(m[1]), int(m[3]), int(m[4]), m)
    for m in _YEAR_FIRST.finditer(text):
        add(int(m[4]), int(m[3]), int(m[1]), m)
    return found


def _percentages(text):
    """The percentages in a text, as {(value, the words used)}."""
    return {(n, m[0]) for m in PERCENT_RE.finditer(text) for n in list(numbers(m[1]))[:1]}


def _unknown_names(summary, document):
    """Runs of capitalised words in the summary with a word that the document does not have."""
    joined = re.sub(r'-\s*\n\s*', '', document)              # a name broken over two lines
    words = set(re.findall(r'[^\W\d_]+', (document + ' ' + joined).lower()))
    letters = re.sub(r'[^\w]|[\d_]', '', document.lower())     # a name printed with spaces: "A S H A"
    initials = ''.join(w[0] for w in re.findall(r'[^\W\d_]+', document.lower()))

    def known(word):
        low = word.lower()
        if len(low) < 3 or low in _NOT_NAMES or low in words or (len(low) > 3 and low in letters):
            return True
        if low.rstrip('s') in words or low + 's' in words or (low.endswith('ies') and low[:-3] + 'y' in words):
            return True
        return word.isupper() and low in initials              # NDA for "Non-Disclosure Agreement"

    found = []
    for sentence in re.split(r'(?<=[.;:!?])\s+', plain(summary)):
        for m in _NAMES.finditer(sentence):
            name = re.sub(r"^(?:The|This|An?) |[\u2019']s\b", '', m[0])
            if m.start() == 0 and ' ' not in name:           # an ordinary word that starts a sentence
                continue
            if not all(known(part) for part in re.findall(r'[^\W\d_]+', name) if part[0].isupper()):
                found.append(name)
    return found


def _acts(summary, document):
    """The Acts named in the summary, as (the words used, whether the document names this Act)."""
    doc = document.lower()
    doc = doc + ' ' + re.sub(r'-\s*\n\s*', '', doc)           # a name broken over two lines
    initials = ''.join(w[0] for w in re.findall(r'[^\W\d_]+', doc))
    for m in ACT_RE.finditer(summary):
        name = re.split(r'\bthe\s+', m[1], flags=re.I)[-1].split()[:-1]    # "See the Contract Act" -> Contract
        while name and name[0].lower() in _NOT_PART_OF_AN_ACT and name[0] != 'IT':      # the IT Act
            name.pop(0)
        if not name:                                          # "the Act", "this Act"
            continue
        # Up to two more words may stand between: "Rent Act" for "Rent Control Act"
        near = r'\W+(?:\w+\W+){0,2}'.join(re.escape(word.lower()) for word in name + ['act'])
        named = bool(re.search(r'\b' + near + r'\b', doc)) or len(name) == 1 and name[0].isupper() and name[0].lower() in initials
        words = ' '.join(name + ['Act'])
        yield f'{words}, {m[2]}' if m[2] else words, named and (not m[2] or m[2] in doc)


def unsupported_facts(summary, document):
    """Return a list of {'kind', 'text'} for facts in summary that document does not support."""
    text, doc = plain(document, law=True), document.lower()
    doc_dates = {d for d, _ in dates(document)}
    doc_numbers = numbers(text) | {float(n) for d in doc_dates for n in d}
    doc_figures, doc_percentages = all_figures(document), {n for n, _ in _percentages(text)}
    cells = {n for cell in re.findall(r'(?<=\|)[^|\n]{1,20}(?=\|)', document) if len(numbers(cell)) == 1 for n in numbers(cell)}
    issues, used = [], set()                 # used: numbers that are part of a fact already looked at

    def check(kind, words, supported):
        used.update(numbers(words), (float(n) for n in re.findall(r'\d+(?:\.\d+)?', words.replace(',', ''))))
        if not supported and not any(i['text'] == words for i in issues):
            issues.append({'kind': kind, 'text': words})

    for (measure, size), words in figures(summary).items():
        if measure == 'rupees':
            # "Rs 2.45 lakh" may stand in a table as "2.45" under the heading "Rs in lakh"
            scale = re.search(r'lakh|lac|crore|thousand', words, re.I)
            in_table = scale and scale[0].lower() in doc and numbers(re.sub(r'[a-z.]+$', '', words[:scale.start()].strip(), flags=re.I)) & doc_numbers
            check('amount', words, (measure, size) in doc_figures or size in doc_numbers or in_table)
        else:
            check('length of time', words, (measure, size) in doc_figures or numbers(words) & cells)
    if FOREIGN_RE.search(summary) and not FOREIGN_RE.search(document):
        for m in FOREIGN_RE.finditer(summary):
            check('currency', m[0], False)
    elif RUPEES_RE.search(summary) and FOREIGN_RE.search(document) and not RUPEES_RE.search(document):
        check('currency', RUPEES_RE.search(summary)[0], False)
    for n, words in sorted(_percentages(plain(summary))):
        check('percentage', words, n in doc_percentages or n in cells)
    for day, words in sorted(dates(summary)):
        check('date', words, day in doc_dates)
    doc_sections = {(kind, number) for kind, number, _ in citations(document, law=True)}
    for kind, number, _ in citations(summary):
        check(kind, f'{kind.capitalize()} {number}', (kind, number) in doc_sections)
    flat = ' '.join(doc.split())
    for words, named in _acts(summary, document):
        check('act', words, named)
    for m in COURT_RE.finditer(summary):
        court = m[1].lower()
        place = [p for p in re.sub(r'high court|of|judicature at', ' ', court).split() if p not in NOT_PLACES]
        generic = 'high court' if 'high court' in court else court
        check('court', m[0], court in flat or generic in flat and all(p in flat for p in place))
    for name in _unknown_names(summary, document):
        if not any(name in i['text'] or i['text'] in name for i in issues):
            check('name', name, False)
    for n in re.findall(r'(?<![\w,.])\d+(?:,\d+)*(?:\.\d+)?', plain(summary)):
        size = float(n.replace(',', ''))
        if size not in used:
            check('number', n, size in doc_numbers)
    return issues
