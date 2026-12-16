"""Check a generated summary against the document it came from.

A summary model can write facts that are not in the document: a different amount,
dollars instead of rupees, a court the case never went to, a date or section that
does not appear. This module finds the amounts, currencies, dates, sections, Acts and courts
a summary mentions and reports the ones the document does not support.
"""
import re

MONTHS = {m: i for i, m in enumerate(
    ['january', 'february', 'march', 'april', 'may', 'june', 'july',
     'august', 'september', 'october', 'november', 'december'], 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS['sept'] = 9
MONTH_RE = r'(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\.?'

AMOUNT_RE = re.compile(r'(?:rs\.?|inr|₹|rupees)\s*([\d,]+(?:\.\d+)?)', re.I)
FOREIGN_RE = re.compile(r'\$|\bdollars?\b|\busd\b|\beuros?\b|€|£|\bpounds? sterling\b', re.I)
SECTION_RE = re.compile(r'\bsection\s+(\d+[a-z]?)\b', re.I)
COURT_RE = re.compile(
    r"\b(supreme court|high court(?: of (?:judicature at )?[a-z]+)?|[a-z]+ high court"
    r"|district court|sessions court|consumer (?:commission|forum)|tribunal)\b", re.I)
DATE_RES = [
    re.compile(r'\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?' + MONTH_RE + r',?\s+(\d{4})\b', re.I),
    re.compile(r'\b' + MONTH_RE + r'\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b', re.I),
    re.compile(r'\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b'),
]
ACT_RE = re.compile(r"\b((?:[A-Z][A-Za-z']*\s+(?:(?:of|and|the|for|to|on|in)\s+)*)+Act),?\s+(\d{4})\b")
NOT_PLACES = {'the', 'a', 'this', 'that', 'said', 'hon', 'honble', 'learned'}


def _digits(s):
    return re.sub(r'[^\d.]', '', s).rstrip('.')


def _dates(text):
    found = set()
    for i, rx in enumerate(DATE_RES):
        for m in rx.finditer(text):
            g = m.groups()
            if i == 0:
                d, mon, y = int(g[0]), MONTHS[g[1].lower().rstrip('.')], int(g[2])
            elif i == 1:
                mon, d, y = MONTHS[g[0].lower().rstrip('.')], int(g[1]), int(g[2])
            else:
                d, mon, y = int(g[0]), int(g[1]), int(g[2])
            if 1 <= d <= 31 and 1 <= mon <= 12:
                found.add(((d, mon, y), m.group(0)))
    return found


def unsupported_facts(summary, document):
    """Return a list of {'kind', 'text'} for facts in summary that document does not support."""
    doc = document.lower()
    doc_amounts = {_digits(a) for a in AMOUNT_RE.findall(document)}
    doc_numbers = {_digits(n) for n in re.findall(r'\d[\d,]*(?:\.\d+)?', document)}
    doc_dates = {d for d, _ in _dates(document)}
    issues = []

    for m in AMOUNT_RE.finditer(summary):
        value = _digits(m.group(1))
        if value and value not in doc_amounts and value not in doc_numbers:
            issues.append({'kind': 'amount', 'text': m.group(0)})
    if not FOREIGN_RE.search(document):
        for m in FOREIGN_RE.finditer(summary):
            issues.append({'kind': 'currency', 'text': m.group(0)})
    for m in SECTION_RE.finditer(summary):
        if not re.search(r'\bsection\s+' + re.escape(m.group(1)) + r'\b', doc, re.I) \
                and not re.search(r'\bs\.\s*' + re.escape(m.group(1)) + r'\b', doc, re.I):
            issues.append({'kind': 'section', 'text': m.group(0)})
    for date, text in _dates(summary):
        if date not in doc_dates:
            issues.append({'kind': 'date', 'text': text})
    for m in ACT_RE.finditer(summary):
        name = re.sub(r"^(?:(?:The|This|That|Under|In|And|Its|It)\s+)+", '', m.group(1)).lower()
        if m.group(2) not in document or ' '.join(name.split()) not in ' '.join(doc.split()):
            issues.append({'kind': 'act', 'text': m.group(0)})
    for m in COURT_RE.finditer(summary):
        court = m.group(1).lower()
        if court in doc:
            continue
        place = re.sub(r'high court|of|judicature at', ' ', court).split()
        place = [p for p in place if p not in NOT_PLACES]
        generic = 'high court' if 'high court' in court else court
        if generic not in doc or (place and not all(p in doc for p in place)):
            issues.append({'kind': 'court', 'text': m.group(0)})
    return issues
