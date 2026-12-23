"""Check that the sections an answer cites are ones LawSage gave the model.

A citation passes when its number and its Act match a section (or article) that was supplied,
or one named inside the supplied text: section 142 of the Negotiable Instruments Act refers to
section 138, so an answer built on section 142 may cite 138. When the answer names no Act
beside the number, the number alone is compared. Anything else is flagged, so the reader knows
it was not checked against the law text.
"""
import re
from difflib import SequenceMatcher

_NUM = r'\d{1,3}[A-Z]{0,2}'
_LIST = rf'{_NUM}(?:\s*\([0-9a-z]{{1,4}}\))*(?:\s*(?:,|and|or|to|&)\s*{_NUM}(?:\s*\([0-9a-z]{{1,4}}\))*)*'
_CITATION = re.compile(rf'(?:\b(?<!sub-)(?<!sub )(?P<section>sections?|secs?\.?|ss?\.|u/s\.?)|(?P<sign>\u00a7\u00a7?)|\b(?:articles?|arts?\.))\s*(?P<numbers>{_LIST})', re.I)

# The short names lawyers use. "IT Act" can mean either of two Acts.
_SHORT = {
    'BNS': ['Bharatiya Nyaya Sanhita'], 'BNSS': ['Bharatiya Nagarik Suraksha Sanhita'], 'BSA': ['Bharatiya Sakshya Adhiniyam'],
    'IPC': ['Indian Penal Code'], 'CRPC': ['Code of Criminal Procedure'], 'CPC': ['Code of Civil Procedure'],
    'NI ACT': ['Negotiable Instruments Act'], 'IT ACT': ['Information Technology Act', 'Income-tax Act'],
    'RTI ACT': ['Right to Information Act'], 'MV ACT': ['Motor Vehicles Act'], 'TP ACT': ['Transfer of Property Act'],
    'TPA': ['Transfer of Property Act'], 'DV ACT': ['Protection of Women From Domestic Violence Act'],
    'PWDVA': ['Protection of Women From Domestic Violence Act'], 'POSH ACT': ['Sexual Harassment of Women at Workplace Act'],
    'POCSO ACT': ['Protection of Children From Sexual Offences Act'], 'POCSO': ['Protection of Children From Sexual Offences Act'],
    'JJ ACT': ['Juvenile Justice Act'], 'RERA': ['Real Estate Act'], 'IBC': ['Insolvency and Bankruptcy Code'],
    'CGST ACT': ['Central Goods and Services Tax Act'], 'GST ACT': ['Central Goods and Services Tax Act'],
    'SC/ST ACT': ['Scheduled Castes and the Scheduled Tribes Act'],
}
_ABBREVIATION = r'(?:Cr\.? ?P\.? ?C\b\.?|C\. ?P\. ?C\.|' + '|'.join(sorted(map(re.escape, _SHORT), key=len, reverse=True)).replace('ACT', 'Act') + r')(?![A-Za-z])'
# "Real Estate (Regulation and Development) Act, 2016", "Code on Wages, 2019", "Constitution of India"
_WORD = r"(?:[A-Z][\w\u2019'&-]*|\([A-Z][^()\n]*\))"
_JOIN = r'(?:(?:of|and|for|to|on|in|at|from|the) )*'
_NAME = (rf'(?:Code (?:of|on) {_WORD}(?: {_JOIN}{_WORD})*|Constitution(?: of India)?'
         rf'|(?:{_WORD},? {_JOIN})*(?:Act|Code|Sanhita|Adhiniyam|Rules|Regulations)\b)(?:,? \(?(?:1[89]|20)\d\d\b)?')
_AFTER = re.compile(rf'(?: ?\([^()\n]{{0,60}}\))?(?:,? (?:clause|sub-?section|proviso|Explanation)[^.;:\n]{{0,30}}?)?'
                    rf',? ?\(?(?:(?:of|under|in|from) )?(?:the )?(?P<act>{_ABBREVIATION}|{_NAME})')
_BEFORE = re.compile(rf'(?P<act>{_ABBREVIATION}|{_NAME})(?:,? (?:1[89]|20)\d\d)?(?: ?\([^()\n]*\))?\)?[,:\u2013\u2014-]? ?\(?(?:Schedule,? )?$')
# "(Bharatiya Nyaya Sanhita, 306)" and "BNS 319": the number stands right after the Act, without the word "section"
_UNITS = r'(?! ?(?:%|(?:hour|day|week|month|year|lakh|crore|rupee|per)))'
_NO_WORD = re.compile(rf'(?:\(|; ?)(?P<act>{_ABBREVIATION}|{_NAME}),? (?P<numbers>{_LIST})(?=\)|;)'
                      rf'|\b(?P<code>BNSS?|BSA|IPC|CrPC|CPC),? (?P<number>{_NUM})(?![\w,]*\d){_UNITS}')
_DOTTED = re.compile(r'\b(B\. ?N\. ?S\. ?S\.|B\. ?N\. ?S\.|B\. ?S\. ?A\.|I\. ?P\. ?C\.)')
_THAT_ACT = re.compile(r',? (?:of|under|in) (?:that|the said|the same|the aforesaid) (?:Act|Code|Sanhita|Adhiniyam)\b')
_YEAR = re.compile(r'\b(?:1[89]|20)\d\d\b')
_STARTS = {'under', 'see', 'per', 'as', 'in', 'by', 'and', 'or', 'also', 'legal', 'basis', 'law', 'both', 'section', 'sections'}
_NOT_NAMES = {'the', 'of', 'and', 'for', 'to', 'in', 'on', 'at', 'from', 'indian', 'india'}
_KINDS = {'act', 'code', 'sanhita', 'adhiniyam', 'rule', 'regulation'}
ANY = '*'                    # "section 5 of that Act": the text does not say here which Act it is
# "S. R. Bommai v. Union of India", "M/s Indian Oil Corporation Ltd. vs. State of U.P."
_PARTY_WORD = r"(?:(?:[A-Z]\.)+|(?:Ltd|Pvt|Co|Corpn|Govt|Smt|Shri|Dr|Mr|Mrs|Ms|St|Anr|Ors)\.|[A-Z][\w\u2019'&/-]*)"
_PARTY = (rf"(?:M/s\.? )?{_PARTY_WORD}(?: (?:(?:of|the|for|through|&) )*(?:{_PARTY_WORD}|\([A-Z][^()\n]{{0,30}}\))"
          rf"| and (?=Others|Another|Ors|Anr)\w+\.?)*")
_CASE = re.compile(rf'(?P<first>{_PARTY}),? (?:v|vs|Vs|versus)\b\.? (?:the )?(?P<second>{_PARTY})')
_BEFORE_A_CASE = {'in', 'see', 'the', 'case', 'judgment', 'as', 'under', 'court', 'supreme', 'high', 'and', 'also', 'landmark'}


def plain(text, law=False):
    """Without Markdown marks, and with ordinary spaces and hyphens: '**Act,\u202f2023**' -> 'Act, 2023'.
    The lines of an Act are joined, because they break in mid-sentence; the lines of an answer stay apart."""
    text = re.sub(r'\*+|__|(?m:^#+ )', '', re.sub('[\u2010\u2011]', '-', text))
    return re.sub(r'\s+', ' ', text) if law else re.sub(r' ?\n\s*', '\n', re.sub(r'[^\S\n]+', ' ', text))


def _tidy(name):
    """'Under the Hindu Marriage Act, 1955' -> 'Hindu Marriage Act, 1955'."""
    name = re.split(r'\b(?:[Tt]he|Under|See) ', name)[-1]
    while name.split(' ')[0].lower() in _STARTS and ' ' in name:
        name = name.split(' ', 1)[1]
    return name


def _words(name):
    return {w.rstrip('s') for w in re.findall(r'[a-z]{2,}', name.lower()) if w not in _NOT_NAMES}


def same_act(name, title):
    """Whether an answer's name for an Act means this Act. A shorter name is fine ('Contract Act'), another year is not."""
    if 'amendment' in name.lower():         # "section 6 of the Hindu Succession (Amendment) Act, 2005" changed section 6 of the 1956 Act
        name = _YEAR.sub('', re.sub(r'\(?amendment\)?', '', name, flags=re.I))
    names = _SHORT.get(re.sub(r'(?<!\w)CR\.? ?P\.? ?C\.?', 'CRPC', name.upper()).replace('C.P.C.', 'CPC'), [name])
    year, title_year = _YEAR.search(name), _YEAR.search(title)
    if year and title_year and year[0] != title_year[0]:
        return False
    title_words = _words(title)
    return any(all(w in title_words or _misspelled(w, title_words) for w in _words(n)) for n in names)


def _misspelled(word, words):
    """Whether a long word is one letter away from one of these: "Nagarak" for "Nagarik"."""
    return len(word) > 6 and any(word[0] == w[0] and SequenceMatcher(None, word, w).ratio() > 0.85 for w in words)


def citations(text, law=False):
    """Every section and article named in an answer or (law=True) an Act, as (kind, number, Act).
    The Act is '' when none is named beside the number, and ANY for "that Act"."""
    text = plain(text, law)
    if not law:
        text = _DOTTED.sub(lambda m: re.sub('[. ]', '', m[0]), text)      # B.N.S. -> BNS
    out = []
    for m in _CITATION.finditer(text):
        act = _AFTER.match(text, m.end()) or _BEFORE.search(text[max(0, m.start() - 160):m.start()])
        act = _tidy(act['act']) if act else ''
        if _words(act) <= _KINDS and act.upper() not in _SHORT:      # only "the Act" or "the Code"
            act = ANY if _THAT_ACT.match(text, m.end()) else ''
        numbers = re.sub(r'\([0-9a-z]{1,4}\)', ' ', m['numbers'])       # 138(b) -> 138
        out += [('section' if m['section'] or m['sign'] else 'article', n.upper(), act) for n in re.findall(_NUM, numbers, re.I)]
    for m in _NO_WORD.finditer('' if law else text):
        act = m['code'] or _tidy(m['act'])
        numbers = re.sub(r'\([0-9a-z]{1,4}\)', ' ', m['number'] or m['numbers'])
        out += [('article' if act.startswith('Constitution') else 'section', n.upper(), act) for n in re.findall(_NUM, numbers, re.I)]
    return out


def cited(text):
    """The section and article numbers named in a piece of text."""
    named = citations(text)
    return {kind: {number for k, number, _ in named if k == kind} for kind in ('section', 'article')}


def _named(answer):
    """The citations of an answer. A number that has an Act in one place keeps it in the others:
    "Code on Social Security, 2020, s. 56(3) ... interest is due under s. 56(4)"."""
    named = citations(answer)
    known = {(kind, number) for kind, number, act in named if act not in ('', ANY)}
    return [c for c in named if c[2] not in ('', ANY) or c[:2] not in known]


def _own(section):
    """A supplied section as (kind, number, title of its Act)."""
    title, number = section['key'].split('|', 1)
    kind = 'section' if number.startswith('s.') else 'article'
    return kind, re.sub(r'^(s\.|Art\.|Article )', '', number).upper(), title


def _fits(citation, law):
    (kind, number, act), (law_kind, law_number, title) = citation, law
    return kind == law_kind and number == law_number and (not act or title == ANY or same_act(act, title))


def sources(answer, sections):
    """The supplied sections as [{'label', 'cited'}], the ones the answer cites first."""
    named = _named(answer)
    out = [{'label': s['label'], 'cited': any(_fits(c, _own(s)) for c in named)} for s in sections]
    return sorted(out, key=lambda s: not s['cited'])


def named_in_notes(answer, sections, library):
    """The sections an answer cites that were not supplied themselves, but that LawSage's note on a
    supplied one names: section 181 of the Motor Vehicles Act, in the note on section 182.
    library is the function that opens the law library; it is only called when it is needed."""
    missing = [c for c in _named(answer) if not any(_fits(c, _own(s)) for s in sections)]
    noted = [(kind, number, act or _own(s)[2]) for s in sections
             for kind, number, act in citations(s.get('note') or '', law=True)]
    wanted = [n for n in noted if any(_fits(c, n) for c in missing)]
    return [s for s in library().sections if any(_fits(n, _own(s)) for n in wanted)] if wanted else []


def supplied(sections):
    """What the model may cite: each supplied section, and the ones its text names. Those belong to
    the same Act unless the text says otherwise ("section 125 of the Code of Criminal Procedure")."""
    allowed = set()
    for s in sections:
        own = _own(s)
        allowed.add(own)
        allowed.update((kind, number, act or own[2]) for kind, number, act in citations(s['text'], law=True))
    return allowed


def cases(text, law=False):
    """The court cases named in an answer or (law=True) an Act: ['Olga Tellis v. Bombay Municipal Corporation']."""
    found = {}
    for m in _CASE.finditer(plain(text, law)):
        first = m['first']
        while first.split(' ')[0].lower().strip('.') in _BEFORE_A_CASE and ' ' in first:
            first = first.split(' ', 1)[1]
        found.setdefault((first + ' v. ' + m['second']).rstrip('.,'))
    return list(found)


def cases_from_memory(answer, sections, question=''):
    """The cases an answer names that neither the supplied text nor the question does. LawSage has no
    judgments, so these come from the model's memory, and it can invent them."""
    def parties(case):
        return set(re.findall(r'[a-z]+', case.lower())) - {'v', 'and', 'of', 'the', 'others', 'another', 'ors', 'anr', 'ltd', 'pvt', 'co', 'air'}
    known = [parties(case) for text in [question, *(s['text'] for s in sections)] for case in cases(text, law=True)]
    return [f'the court case "{case}"' for case in cases(answer)
            if not any(parties(case) <= other or other <= parties(case) for other in known)]


def unchecked(answer, sections):
    """Citations in the answer that are not among the supplied sections, e.g. ['section 420',
    'section 498A of the Bharatiya Nyaya Sanhita, 2023']."""
    allowed = supplied(sections)
    out = {}
    for citation in _named(answer):
        kind, number, act = citation
        if act == ANY:
            citation, act = (kind, number, ''), ''
        if not any(_fits(citation, law) for law in allowed):
            named = any(kind == k and number == n for k, n, _ in allowed)    # the number is fine, the Act is not
            out[f'{kind} {number}' + (f' of the {act}' if act and named else '')] = (kind != 'section', len(number), number)
    return sorted(out, key=out.get)
