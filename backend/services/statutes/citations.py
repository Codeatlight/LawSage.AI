"""Check that the sections an answer cites are ones LawSage gave the model.

A citation passes when its number matches a section (or article) that was supplied, or one
named inside the supplied text: section 142 of the Negotiable Instruments Act refers to
section 138, so an answer built on section 142 may cite 138. Anything else is flagged, so
the reader knows it was not checked against the law text.
"""
import re

_NUM = r'\d{1,3}[A-Z]{0,2}'
_LIST = rf'{_NUM}(?:\s*\([0-9a-z]{{1,4}}\))*(?:\s*(?:,|and|or|to|&)\s*{_NUM}(?:\s*\([0-9a-z]{{1,4}}\))*)*'
_SECTION = re.compile(rf'\b(?:sections?|secs?\.?|ss?\.|u/s\.?)\s*({_LIST})', re.I)
_ARTICLE = re.compile(rf'\b(?:articles?|arts?\.)\s*({_LIST})', re.I)


def _numbers(found):
    numbers = set()
    for group in found:
        group = re.sub(r'\([0-9a-z]{1,4}\)', ' ', group)          # 138(b) -> 138
        numbers.update(n.upper() for n in re.findall(_NUM, group))
    return numbers


def cited(text):
    """The section and article numbers named in a piece of text."""
    return {'section': _numbers(_SECTION.findall(text)), 'article': _numbers(_ARTICLE.findall(text))}


def _own_number(section):
    number = section['key'].split('|', 1)[1]
    kind = 'section' if number.startswith('s.') else 'article'
    return kind, re.sub(r'^(s\.|Art\.|Article )', '', number).upper()


def sources(answer, sections):
    """The supplied sections as [{'label', 'cited'}], the ones the answer cites first."""
    named = cited(answer)
    out = [{'label': s['label'], 'cited': _own_number(s)[1] in named[_own_number(s)[0]]} for s in sections]
    return sorted(out, key=lambda s: not s['cited'])


def supplied(sections):
    """Numbers the model may cite: each supplied section's own number, and those named in its text."""
    allowed = {'section': set(), 'article': set()}
    for s in sections:
        kind, number = _own_number(s)
        allowed[kind].add(number)
        for k, nums in cited(s['text']).items():
            allowed[k] |= nums
    return allowed


def unchecked(answer, sections):
    """Citations in the answer that are not among the supplied sections, e.g. ['section 420']."""
    allowed = supplied(sections)
    out = []
    for kind, nums in cited(answer).items():
        out += [f'{kind} {n}' for n in sorted(nums - allowed[kind], key=lambda n: (len(n), n))]
    return out
