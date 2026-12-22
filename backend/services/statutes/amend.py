"""Bring an older copy of an Act up to date with the Acts of Parliament that changed it.

Indian amending Acts are written as exact instructions:

    In section 45, for the words "rules or regulations", the words "rules, regulations,
    directions or orders" shall be substituted.

read() turns such text into a list of changes, and apply() makes them in an Act's sections.
Nothing is guessed: an instruction that is not fully understood, or whose words are not
found where it says, is reported and left alone.
"""
import re
from collections import namedtuple

# what: replace, omit, insert after/before (words); replace_unit, omit_unit, insert_unit after/before,
#       append, renumber (a whole clause, sub-section or section); heading; None if not understood
# path: where, e.g. [('section', '45'), ('sub-section', '2')]
# item: which part of the amending section says so, e.g. (a)(ii): some parts start later than others
Change = namedtuple('Change', 'what path old new where item text')

UNITS = ('sub-section', 'sub-clause', 'sub-item', 'sub-paragraph', 'section', 'article', 'clause', 'item', 'paragraph', 'proviso', 'Explanation',
         'row', 'column', 'Note')           # of a table: "against serial number 7, in column C"
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6}


# ---------------------------------------------------------------- reading the amending Act

def tidy(text):
    """One space between words, "section46" and "( 4)" put right, and every quotation mark
    made a curly one that shows whether it opens or closes."""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\b((?:sub-)?(?:section|clause|paragraph|item)s?)(?=[\d(])', r'\1 ', text)
    text = re.sub(r'\( | (?=[,;:.)])', lambda m: m[0].strip(), text)
    text = re.sub(r'([,;])(?=[A-Za-z(])', r'\1 ', text)
    text = text.replace('\u2018\u2018', '\u201c').replace('\u2019\u2019', '\u201d').replace("''", '"')
    out, inside = [], False
    for i, c in enumerate(text):
        if c in '"\'':
            opens = (text[i - 1:i] or ' ') in ' (\u2014\u2013-:'
            closes = (text[i + 1:i + 2] or ' ') in ' ;.,:)'
            if opens == closes:
                opens = c == '"' and not inside        # between two letters: an apostrophe, or a missing space
            c = ('\u201c' if opens else '\u201d') if c == '"' else ('\u2018' if opens else '\u2019')
        if c in '\u201c\u201d':
            inside = c == '\u201c'
        out.append(c)
    return ''.join(out)


_ENDS_QUOTE = re.compile(r'\s*(?:[;.,]|$|(?:shall|oc+ur+ing|wherever)\b)')     # not the apostrophe in "owner's"
_CLOSES = {'\u201c': '\u201d', '\u2018': '\u2019'}


def mask(text):
    """Swap each quoted passage for a numbered mark, so its own (a), (b) and commas are not
    read as part of the instruction. Returns the text with marks, and the passages."""
    out, quotes, i = [], [], 0
    while i < len(text):
        c, end = text[i], None
        if c == '\u201c':
            depth = 0
            for j in range(i, len(text)):
                depth += (text[j] == '\u201c') - (text[j] == '\u201d')
                if not depth:
                    end = j
                    break
        if c == '\u201c' and end is None and text[:i].rstrip(' \u2014\u2013-:').endswith('namely') and not re.search('shall be (?:sub|ins|omi)', text[i:]):
            end = len(text)                     # the closing mark of the last new passage is missing
        if c in _CLOSES and end is None:        # single quotes, and passages with a mark missing inside
            end = next((j for j in range(i + 1, len(text)) if text[j] == _CLOSES[c] and _ENDS_QUOTE.match(text, j + 1)), None)
        if end is None:
            out.append(c)
            i += 1
        else:
            out.append(f'\u27e6{len(quotes)}\u27e7')
            quotes.append(text[i + 1:end].strip())
            i = end + 1
    return ''.join(out), quotes


_ROMAN = {'i': 1, 'v': 5, 'x': 10, 'l': 50}


def _roman(label):
    if not label or set(label) - set(_ROMAN):
        return None
    values = [_ROMAN[c] for c in label]
    return sum(-v if v < max(values[i:]) else v for i, v in enumerate(values))


def _alpha(label):
    """a=1 ... z=26, then za=27 ... zz=52, zza=53 (how long lists go on in Acts). Letters
    after that are later insertions: aa sits between a and b, zka between zk and zl, and cA
    between c and ca."""
    z = 0
    while z < len(label) - 1 and label[z] == 'z':
        z += 1
    added = lambda c: ord(c) - 96 if c.islower() else (ord(c) - 64) / 30
    return 26 * z + ord(label[z]) - 96 + sum(added(c) / 100 ** k for k, c in enumerate(label[z + 1:], 1))


def _orders(label):
    """The ways to read a list label: its kind and place, e.g. 'i' is both roman 1 and letter 9."""
    label = label.replace('-', '')
    if label[0].isdigit():
        digits = re.match(r'\d+', label).group()
        rest = label[len(digits):].lower()
        return [('number', int(digits) + (_alpha(rest) / 100 if rest else 0))]
    case = 'upper' if label.isupper() else 'lower'
    ways = [(case + ' letter', _alpha(label.lower() if case == 'upper' else label))] if len(label) < 5 else []
    if _roman(label.lower()):
        ways.append((case + ' roman', float(_roman(label.lower()))))
    return ways


def levels(labels, gap=1):
    """How deep each label of a nested list is: (a) (i) (ii) (b) -> 0 1 1 0.

    A label continues the innermost open list it can follow; otherwise it starts a new one.
    `gap` is how far a list may jump, because Acts leave gaps where clauses were omitted."""
    follows = lambda way, last: way[0] == last[0] and 0 < way[1] - last[1] <= gap + 0.27
    open_lists, depths = [], []
    for n, label in enumerate(labels):
        ways = _orders(label)
        choice = None
        for depth in range(len(open_lists) - 1, -1, -1):
            kind = open_lists[depth][0]
            fits = [w for w in ways if follows(w, open_lists[depth])]
            if fits and label.lower() == 'i' and kind.endswith('letter'):     # (h) (i): the next letter, or a list inside (h)?
                for later in labels[n + 1:]:
                    if later.lower() == 'ii':
                        fits = []
                    if later.lower() in ('i', 'ii', 'j') or any(follows(w, o) for w in _orders(later) for o in open_lists[:depth]):
                        break
            if fits:
                choice = depth, fits[0]
                break
        if choice:
            depth, way = choice
            del open_lists[depth + 1:]
            open_lists[depth] = way
        else:
            open_lists.append(min(ways, key=lambda w: w[1]))
            depth = len(open_lists) - 1
        depths.append(depth)
    return depths


_LABEL = re.compile(r'\((\d+[A-Z]{0,2}|[a-z]{1,3}|[A-Z]{1,3}|Z-I|[ivxl]+|[IVXL]+)\)')
_STARTS_INSTRUCTION = re.compile(r'\s*(?:[Ii]n|[Ff]or|[Aa]fter|[Bb]efore|[Tt]he|[Cc]lauses?|[Ss]ub-(?:section|clause|item|paragraph)s?|[Ss]ections?|[Ii]tems?|Explanation|[Pp]roviso|'
                                 r'an?|any|Chapter|Schedule|under|with|from|existing|at|throughout)\b(?! [Ss]aid)')
_REFERENCE_BEFORE = re.compile(r'(?:(?:sections?|clauses?|items?|paragraphs?|proviso|rules?|articles?|Explanation)|(?<![;:\u2014\u2013,.]) (?:and|or|to)|(?<=\)),)\s*$')


def _instructions(text):
    """The nested list of an amending section: (label such as (a)(ii), heading texts from the
    outside in, own text) of each instruction."""
    found = [m for m in _LABEL.finditer(text)
             if _STARTS_INSTRUCTION.match(text, m.end()) and not _REFERENCE_BEFORE.search(text[max(0, m.start() - 20):m.start()])]
    if not found:
        return [('', [], text)]
    depths = levels([m.group(1) for m in found])
    heads, labels, leaves = [text[:found[0].start()]], [], []
    for i, m in enumerate(found):
        own = text[m.end():found[i + 1].start() if i + 1 < len(found) else len(text)]
        del heads[depths[i] + 1:], labels[depths[i]:]
        labels.append(m[0])
        if i + 1 < len(found) and depths[i + 1] > depths[i]:
            heads.append(own)
        else:
            leaves.append((''.join(labels), list(heads), own))
            heads.append('')
    return leaves


_ONE = r'(?:\((?:\d+[A-Z]{0,2}|[a-zA-Z]{1,8}|Z-I)\)|\d+[A-Z]{0,3}\b|[IVX]+\b|(?<=column )[A-H]\b)'
_UNIT = re.compile(r'(?:\b(?P<nth>first|second|third|fourth|fifth|sixth|existing|last) )?\b(?P<unit>[Ss]ection|[Ss]ub-section|[Cc]lause|' + '|'.join(UNITS)
                   + r')s?\b(?: (?P<labels>' + _ONE + r'(?:(?:,| and| or|, and| to) ' + _ONE + r')*))?')


def _paths(phrase):
    """'clause (a) of sub-section (2)' -> [[('sub-section', '2'), ('clause', 'a')]]; one path for each of 'clauses (a) and (b)'."""
    found = []
    for m in _UNIT.finditer(phrase):
        unit = m['unit'] if m['unit'] in ('Explanation', 'Note') else m['unit'].lower().replace('article', 'section')
        if m['labels']:
            labels = [x.strip('()') for x in re.findall(_ONE, m['labels'])] or [m['labels']]
            if ' to ' in m['labels'] and len(labels) == 2 and labels[0].isdigit() and labels[1].isdigit():
                labels = [str(n) for n in range(int(labels[0]), int(labels[1]) + 1)]
        else:
            labels = [str(ORDINALS.get(m['nth'], -1 if m['nth'] in ('existing', 'last') else 1))]
        found.append((unit, labels))
    if re.search(r'\b(?:of|to) (?:the )?(?:said )?(?:first |second |third )?(?:' + '|'.join(UNITS) + ')', phrase):
        found.reverse()
    paths = [[]]
    for unit, labels in found:
        paths = [p + [(unit, label)] for p in paths for label in labels]
    return paths


_OF_THE_ACT = re.compile(r'\b(?:of|to) (?:the )?(?:(?:principal|said) Act|Code\b|Constitution\b|[A-Z][\w\u2019 -]*(?:\([^)]*\)[\w\u2019 -]*)*\b(?:Act|Code)\b(?:, \d{4})?)(?: \(hereinafter[^)]*\))?')
_LINKS = set('the of to said and or as so in thereof thereto existing re-lettered relettered renumbered re-numbered numbered lettered '
             'substituted inserted amended omitted both'.split())


def _whole_units(phrase):
    """The paths a phrase names, or None if it says anything more than that."""
    phrase = _OF_THE_ACT.sub(' ', phrase)
    if re.fullmatch(r'\W*(?:Chapter|Part) [IVXLC]+\W*', phrase):
        return [[('chapter', phrase.split()[1])]]
    extra = [w for w in re.findall(r"[^\W\d_][\w\u2019-]*", _UNIT.sub(' ', phrase)) if w.lower() not in _LINKS]
    return None if extra else _paths(phrase)


_IN = re.compile(r'\b[Ii]n (?=(?:the )?(?:(?:first|second|third|fourth|fifth|existing|said) )?(?:' + '|'.join(UNITS) + r')s?\b|(?:the )?(?:marginal heading|long line|opening portion|heading)\b)'
                 r'((?:[^,\u2014\u2013:;\u27e6]|,(?= (?:and )?' + _ONE + r'))*)')
_SUBSTITUTED = 'sub(?:sti|si)tuted'         # one Act has "subsituted"
_WORDS = r'(?:word|figure|letter|bracket|expression|number|symbol|sign|abbreviation|punctuation|comma|sentence|percentage|portion)s?\b'
_NO_QUOTE = '[^\u27e6]*'
_Q = '\u27e6(\\d+)\u27e7'


def _read_one(rest, quotes):
    """One instruction, without its "in section 5, in clause (a)" -> what to do, or None."""
    q = lambda n: quotes[int(n)]
    count = len(re.findall(_Q, rest))         # an instruction with more or fewer passages than expected is not understood
    substituted, inserted = re.search(_SUBSTITUTED, rest), re.search('inserted|added', rest)
    m = re.search(f'portion beginning (?:with|from){_NO_QUOTE}{_Q}{_NO_QUOTE}ending with{_NO_QUOTE}{_Q}(?:{_NO_QUOTE}{_Q})?', rest)
    if m and count == (3 if substituted else 2):
        return 'replace_between', None, [q(m[1]), q(m[2])], q(m[3]) if substituted else '', ''
    m = re.search(rf'^\W*(?:the )?(?:\w+,? (?:and )?)*?{_WORDS}{_NO_QUOTE}{_Q}({_NO_QUOTE}(?:{_Q}{_NO_QUOTE})*?)shall be omitted', rest)
    if m and not re.match(r'\W*(?:for|after|before)\b', rest):
        return 'omit', None, [q(n) for n in re.findall(_Q, m.group(0))], '', m[2]
    m = re.search(rf'\bafter (?:the )?{_NO_QUOTE}?{_WORDS}{_NO_QUOTE}{_Q}{_NO_QUOTE}{_Q} shall be omitted', rest)
    if m and count == 2:
        return 'omit after', None, [q(m[1]), q(m[2])], '', ''
    m = re.search(rf'\b[Ff]or (?:the )?{_NO_QUOTE}?{_WORDS}{_NO_QUOTE}{_Q}({_NO_QUOTE}\bor {_NO_QUOTE}{_Q}{_NO_QUOTE}|{_NO_QUOTE}){_Q}({_NO_QUOTE})', rest)
    if m and substituted and count == (3 if m[3] else 2):
        return 'replace', None, [q(m[1])] + ([q(m[3])] if m[3] else []), q(m[4]), m[2] + m[5]
    m = re.search(rf'\b([Aa]fter|[Bb]efore) (?:the )?{_NO_QUOTE}?{_WORDS}{_NO_QUOTE}{_Q}({_NO_QUOTE}){_Q}', rest)
    if m and inserted and count == 2:
        return 'insert ' + m[1].lower(), None, [q(m[2])], q(m[4]), m[3]
    m = re.search(rf'(?P<unit>{_NO_QUOTE}?) shall be (?:re-?)?(?:numbered|lettered) as (?P<new>{_NO_QUOTE}?)(?: thereof)?(?:,? and,? (?P<side>after|before) {_NO_QUOTE}{_Q})?[\s.;]*$', rest)
    if m:
        return 'renumber', m['unit'], m['new'], q(m[4]) if m[4] else '', m['side'] or ''
    if count > 1:
        return None
    m = re.search(rf'\b[Ff]or (?:the )?({_NO_QUOTE}?),? the following\b{_NO_QUOTE}{_Q}', rest)
    m = m or re.search(rf'\b[Ff]or (?:the )?(marginal heading), the marginal heading {_Q}', rest)
    if m and substituted:
        for name, what in (('marginal heading', 'heading'), ('opening portion', 'replace_opening'), ('long line', 'replace_closing')):
            if name in m[1]:
                return what, m[1].replace(name, ''), None, q(m[2]), ''
        return 'replace_unit', m[1], None, q(m[2]), ''
    m = re.search(rf'\b([Aa]fter|[Bb]efore) (?:the )?({_NO_QUOTE}?),? the following\b{_NO_QUOTE}{_Q}', rest)
    if m and inserted:
        side, unit = m[1].lower(), m[2]
        if ' and before ' in unit:          # "after sub-section (14) and before the Explanation"
            side, unit = 'before', unit.split(' and before ')[1]
        return 'insert_unit ' + side, unit, None, q(m[3]), ''
    m = re.search(rf'\bthe following\b{_NO_QUOTE}(?:inserted|added){_NO_QUOTE}{_Q}', rest)
    if m:
        return 'append', None, None, q(m[1]), ''
    m = re.search(rf'^\W*(?:\d+\. )?(?:[Tt]he )?({_NO_QUOTE}?) shall be omitted', rest)
    if m:
        return 'omit_unit', m[1], None, '', ''
    return None


# Two instructions in one sentence: "..., the words "x" shall be omitted; and after clause (b), ..."
_NEXT_ONE = re.compile(r'(?:(?<=omitted)|(?<=inserted)|(?<=stituted)|(?<=\u27e7))(?:; ?(?:and )?|,? and )(?=(?:in|for|after|before|the|section|sub-section|clause)\b)')


def read(text):
    """The changes an amending section makes, in order. Text that is not understood comes
    back as a Change with what=None."""
    text = re.sub('\u201c(Explanation|proviso)\u201d(?=, the following)', r'\1', tidy(text))
    text, quotes = mask(text)
    text = re.sub(r'\b(?:[Aa]gainst|[Ii]n) (?:[Ss]erial number|Sl\. ?No\.) ?(?=\d)', 'in row ', text)
    text = re.sub(r'\bserial number (\d+[A-Z]?) and the entries relating thereto', r'row \1', text)
    shown = lambda s: re.sub(_Q, lambda m: '\u201c' + quotes[int(m[1])] + '\u201d', s).strip()
    changes = []
    for item, heads, own in _instructions(text):
        for part in (p for p in _NEXT_ONE.split(own) if p.strip(' ;.,\u2014\u2013-')):
            base, rest = [[]], part
            for h in heads + [part]:
                for m in _IN.finditer(h):
                    if h is part and '\u27e6' in h[:m.start()]:
                        break
                    if h is part:
                        rest = h[m.end():]
                    new = [[('heading', '')]] if re.search(r'\bheading', m[0]) else _paths(_OF_THE_ACT.sub(' ', m[1]))
                    base = [b + n for b in base for n in new]
            got = _read_one(rest, quotes)
            targets = _whole_units(got[1]) if got and got[1] else [[]]
            if not got or targets is None:
                if got or re.search(r'shall be|namely', part):
                    changes.append(Change(None, base[0], None, None, '', item, shown(' '.join(heads + [part]))[:600]))
                continue
            what, _, old, new, where = got
            if what == 'insert_unit after':
                targets = targets[-1:]
            for b in base:
                if what == 'replace_unit':       # "for sections 61 to 81, the following ...": 62 to 81 go, then 61 is replaced
                    changes += [Change('omit_unit', b + t, None, '', 'replaced', item, shown(part)[:600]) for t in targets[:0:-1]]
                changes += [Change(what, b + t, old, new, where, item, shown(part)[:600]) for t in (targets[:1] if what == 'replace_unit' else targets)]
    return changes


# ---------------------------------------------------------------- changing the older text

class Problem(Exception):
    """An instruction that could not be carried out as written."""


_SAME = {'\u201c': '"', '\u201d': '"', '\u201f': '"', '\u201e': '"', '\u2018': "'", '\u2019': "'", '\u2013': '-', '\u2014': '-', '\u2212': '-'}


def _plain(text, letters_only):
    """The text without spaces and with one kind of quote and dash (or with letters and digits
    only), for comparing; and where each of its characters was."""
    kept = [(_SAME.get(c, c), i) for i, c in enumerate(text)
            if (c.isalnum() if letters_only else not (c.isspace() or c in '*\u2015\u2016'))]
    return ''.join(c for c, _ in kept), [i for _, i in kept]


def find_words(text, words, start=0, end=None):
    """Every place the words are, whatever the spacing and kind of quotes: [(start, end)].
    If they are nowhere, commas, hyphens and other signs are ignored too."""
    end = len(text) if end is None else end
    for letters_only in (False, True):
        plain, places = _plain(text[start:end], letters_only)
        wanted, _ = _plain(words, letters_only)
        found, at = [], 0
        while wanted and (at := plain.find(wanted, at)) != -1:
            a, b = start + places[at], start + places[at + len(wanted) - 1] + 1
            whole = not (wanted[0].isalnum() and a > 0 and text[a - 1].isalnum()) and not (wanted[-1].isalnum() and b < len(text) and text[b].isalnum())
            if whole:
                if letters_only and words[-1] in ',;:.' and text[b:b + 1] in tuple(',;:.'):
                    b += 1
                if letters_only and words[0] in ',;' and text[:a].rstrip()[-1:] in tuple(',;'):
                    a = len(text[:a].rstrip()) - 1
                found.append((a, b))
            at += len(wanted) if whole else 1
        if found:
            return found
    return []


_MARK = re.compile(r'(?:(?<=\n)|(?<=\A)|(?<=[\u2014\u2013:;-] )|(?<=[\u2014\u2013:;-])|(?<=; or )|(?<=; and )|(?<=, and )|(?<=\) )|(?<=\. )|(?<=\| ))\(\s?(\d+[A-Z]{0,3}|[a-z]{1,4}|[a-z]{1,2}[A-Z]|[ivxl]+|[A-Z]{1,2}|[IVXL]+)\s?\)(?=\W)')


def marks(text):
    """The labels that open a sub-section, clause and so on: [(place, label, depth)]. The lists
    inside a table row are left out: they belong to its cells."""
    rows = [m.span() for m in re.finditer(r'^.* \| .*$', text, re.M)]
    kept = [m for m in _MARK.finditer(text) if not any(a <= m.start() < b for a, b in rows)]
    kept = [m for m in kept
            if text[m.start() - 1:m.start()] != ' ' or not re.search(r'(?:section|clause|item|paragraph)s? \([^()]*\)(?:,| and| or)? $', text[max(0, m.start() - 40):m.start()])]
    return [(m.start(), m.group(1), d) for m, d in zip(kept, levels([m.group(1) for m in kept], gap=6))]


_PROVISO = re.compile(r'(?:(?<=\n)|(?<=: )|(?<=; )|(?<=\. )|(?<=\A))(?:Provided\b|Explanation)')


def _find_unit(text, span, unit, label):
    """The part of text[span] that is this unit, e.g. ('clause', 'b')."""
    start, end = span
    if unit in ('proviso', 'Explanation'):
        word = 'Provided' if unit == 'proviso' else 'Explanation'
        starts = [m.start() for m in _PROVISO.finditer(text[start:end])]
        own, numbered = [s for s in starts if text.startswith(word, start + s)], []
        if unit == 'Explanation' and label != '-1':
            numbered = [s for s in own if re.match(r'Explanation ?\(?' + re.escape(label) + r'\)?\W', text[start + s:])]
            if numbered:
                own, label = numbered[:1], '1'
            elif not label.isdigit():
                return None
        n = int(label)
        if unit == 'Explanation' and not start and n == 1 and len(own) > 1 and not numbered:
            n = -1               # "in the Explanation" of a section: not the one inside a sub-section, so the last
        if not own or n > len(own):
            return None
        a = own[n - 1 if n > 0 else -1]
        later = [s for s in starts if s > a]
        if unit == 'Explanation':       # "Provided that" straight after an Explanation is a proviso to it
            while later and text.startswith('Provided that', start + later[0]):
                later.pop(0)
        return start + a, start + later[0] if later else end
    if unit in ('row', 'Note'):
        rows = [m.start() for m in re.finditer(r'^(?:\d+[A-Z]*\. |Note\b)' if unit == 'Note' else r'^\d+[A-Z]*\. ', text[start:end], re.M)]
        own = [r for r in rows if text.startswith(f"{'Note ' * (unit == 'Note')}{label}.", start + r)]
        return (start + own[0], start + min([r for r in rows if r > own[0]], default=end - start)) if own else None
    if unit == 'column':
        cells = [m.start() for m in re.finditer(r'\||\Z', text[start:end].split('\n')[0])]
        n = ord(label) - ord('A')
        return (start + cells[n - 1] + 2, start + cells[n]) if 0 < n < len(cells) else None
    cell = text.rfind(' | ', text.rfind('\n', 0, start) + 1, start) + 3
    if cell > 2:                    # inside a table row: the lists of this cell
        inside = [(cell + place, *rest) for place, *rest in marks(text[cell:end]) if cell + place >= start]
    else:
        inside = [m for m in marks(text) if start <= m[0] < end]
    same = [m for m in inside if m[1] == label]
    if start and len(same) > 1 and same[0][0] == start:       # a clause (i) inside the clause (i) being searched
        same = same[1:]
    if not same:
        return None
    place, _, depth = min(same, key=lambda m: (m[2], m[0]))
    after = [m[0] for m in inside if m[0] > place and m[2] <= depth]
    return place, after[0] if after else end


def locate(text, path):
    """The span of the unit a path names, up to the next unit of its kind (see _own_end)."""
    span = 0, len(text)
    for unit, label in path:
        span = _find_unit(text, span, unit, label)
        if span is None:
            raise Problem('no ' + ' '.join(f'{u} ({n})' for u, n in path))
    return span


def _own_end(text, span, path):
    """Where a clause itself ends: provisos and closing words after the last clause belong to
    the sub-section, so replacing or omitting the clause must leave them. Those between two
    clauses are part of the first."""
    start, end = span
    if not path or path[-1][0] in ('sub-section', 'section', 'proviso', 'Explanation'):
        return end
    depth = {place: d for place, _, d in marks(text)}
    if depth.get(end) == depth.get(start):
        return end
    later = re.search(r'\n(?=(?:Provided\b|Explanation|[a-z]{2,}|[A-Z][a-z]+ ))', text[start:end])
    return start + later.start() if later else end


def lay_out(text):
    """New text on separate lines, as the older text is, so later changes find their place in it."""
    if '\u2016' in text or ' | ' in text:       # the rows of a table stay whole
        parts = [p.strip() for p in re.sub(r' (?=TABLE\W*\u2016)', '\n', text).split('\u2016')]
        return '\n'.join(p if ' | ' in p else lay_out(p) for p in parts if p)
    text = re.sub(r'(?<=[\u2014\u2013:;.]) (?=\((?:\d+[A-Z]{0,2}|[a-z]{1,4}|[ivxl]+|[A-Z])\) )', '\n', text)
    text = re.sub(r'(?<=[;:,]) (and|or) (?=\((?:\d+|[a-z]{1,4}|[ivxl]+|[A-Z])\) )', r' \1\n', text)
    return re.sub(r'(?<=[:;.]) (?=(?:Provided (?:that|further|also)|Explanation(?: ?\d+| [IVX]+)?\.?\s?[\u2014\u2013-]))', '\n', text)


_EVERYWHERE = re.compile(r'wher(?:e ?)?ever|\bboth\b|at (?:all|the (?:two|three|four)) (?:the )?places|each place|throughout')
_FIRST = re.compile(r'first oc+ur+ing|at the first place|where they first occur|for the first time')


def _places(text, span, words, where):
    """The places the instruction means, of all those where the words are."""
    found = find_words(text, words, *span)
    if not found:
        raise Problem('words not found')
    if re.search('at the end', where):
        return found[-1:]
    if _FIRST.search(where):
        return found[:1]
    if len(found) > 1 and not _EVERYWHERE.search(where):
        proviso = re.search(r'\n(?:Provided|Explanation)', text[span[0]:span[1]])
        found = [f for f in found if proviso and f[1] <= span[0] + proviso.start()]
        if len(found) != 1:           # a proviso or Explanation is always named when it is meant
            raise Problem('words found more than once')
    return found


def change_text(text, change, path):
    """The text of one section after one change; path is the place inside the section."""
    what, new = change.what, lay_out(change.new or '')
    if what == 'renumber':
        return _renumber(text, change, path, new)
    span = locate(text, path)
    if what == 'omit after':
        for _, b in find_words(text, change.old[0], *span):
            m = re.match(r'(\W{0,3})' + re.escape(change.old[1]) + r'\b', text[b:])
            if m:
                return text[:b] + m[1].rstrip(' ') + text[b + m.end():]
        raise Problem('words not found')
    if what == 'replace_between':
        first, last = (find_words(text, words, *span) for words in change.old)
        ends = [b[1] for b in last if first and b[1] > first[0][0]]
        if not ends:
            raise Problem('words not found')
        return text[:first[0][0]] + new + text[ends[0]:]
    if what in ('replace', 'omit', 'insert after', 'insert before'):
        found = sorted({p for words in change.old for p in _places(text, span, words, change.where)})
        found = [p for p in found if not any(q != p and q[0] <= p[0] and p[1] <= q[1] for q in found)]     # "Board" in "Appellate Board"
        for a, b in reversed(found):
            if what == 'replace':
                text = text[:a] + new + text[b:]
            elif what == 'omit':
                text = text[:a].rstrip(' ') + ' ' + text[b:].lstrip(' ')
            elif what == 'insert after':
                text = text[:b] + ' ' + new + text[b:]
            else:
                text = text[:a] + new + ' ' + text[a:]
        return text
    if what in ('replace_opening', 'replace_closing'):
        inner = [m[0] for m in marks(text) if span[0] < m[0] < span[1]]
        if not inner:
            raise Problem('no clauses to keep')
        if what == 'replace_opening':
            label = re.match(r'\(\w+\) ', text[span[0]:])
            return _join(text[:span[0] + (label.end() if label else 0)] + new, '', text[inner[0]:])
        begins = '\n' + ' '.join(new.split()[:4]).rstrip(',:\u2014\u2013-')       # it can hold a list of its own:
        end = text.find(begins, *span)                          # "he shall be punishable\u2014 (i) ..."
        end = _own_end(text, (inner[-1], span[1]), [('clause', '')]) if end < 0 else end
        proviso = re.search(r'\n(?:Provided|Explanation)', text[end:span[1]])
        return _join(text[:end], new, text[end + proviso.start() if proviso else span[1]:])
    end = _own_end(text, span, path)
    if what == 'append' and new.startswith('Provided') and path and path[-1][0] != 'Explanation':
        explanation = text.rfind('\nExplanation', span[0], end)      # a proviso goes before it
        end = explanation if explanation > 0 else end
    if what in ('append', 'insert_unit after'):
        return _join(text[:end], new, text[end:])
    if what in ('omit_unit', 'replace_unit') and any(unit == 'column' for unit, _ in path):       # inside a cell: no new line
        rest = text[end:].lstrip(' ')
        return text[:span[0]] + ' '.join(new.split()) + ' ' * (bool(new) and rest[:1] not in ('', '\n')) + rest
    if what in ('omit_unit', 'replace_unit'):
        return _join(text[:span[0]], new, text[end:])
    if what == 'insert_unit before':
        return _join(text[:span[0]], new, text[span[0]:])
    raise Problem('not understood')


def tidy_marks(text):
    """No space before a comma or full stop, and no two of them where old and new text meet."""
    text = re.sub(r'  +', ' ', re.sub(r' +(?=[,;:.](?:\s|$))', '', text))
    return re.sub(r'(?<![.,;])(?:([,;.])\1|[,;]([;.]))(?![.,;])', r'\1\2', text)


def _join(before, new, after):
    return '\n'.join(p for p in (x.strip('\n ') for x in (before, new, after)) if p)


def _renumber(text, change, path, new):
    to = _paths(change.old)[0]
    if not to:
        raise Problem('not understood')
    unit, label = path[-1] if path else ('section', '')
    if unit == 'section':                      # the whole section becomes its sub-section (1)
        text = text if text.startswith('(1)') else f'({to[-1][1]}) {text}'
        return _join(text, new, '')
    span = locate(text, path)
    if unit == 'Explanation':
        text = text[:span[0]] + f'Explanation {to[-1][1]}' + text[span[0] + len('Explanation'):]
    else:
        text = text[:span[0]] + re.sub(r'\(\s?' + re.escape(label) + r'\s?\)', f'({to[-1][1]})', text[span[0]:], count=1)
    if not new:
        return text
    end = span[0] if change.where == 'before' else locate(text, path[:-1] + [to[-1]])[1]
    return _join(text[:end], new, text[end:])


# "54A. (1) An application..." but not "under section 54N. (4) Where..."
_NEW_SECTION = re.compile(r'(?:\A|(?<= )|(?<=\n))(?<!section )(?<!sections )(?<!and )(?<!or )(?<!to )(?<!, )(\d+[A-Z]{0,3})\. ?(?=[A-Z(\u2018\u201c])')


def new_sections(text, headings):
    """Sections written out in full in an amending Act: [(number, heading, text)]. The heading
    is printed in the margin (then it is in `headings`) or before the text, with a dash."""
    starts = list(_NEW_SECTION.finditer(text))
    starts = starts[:1] + [m for m in starts[1:] if m[1] in headings or re.match(r'\d+[A-Z]', m[1])
                           or re.match(r'[A-Z][^.]{3,150}\.\s?[\u2014\u2013-]', text[m.end():])]
    if not starts:
        raise Problem('no section in the new text')
    out = []
    for i, m in enumerate(starts):
        body = text[m.end():starts[i + 1].start() if i + 1 < len(starts) else len(text)].strip()
        heading = headings.get(m[1], '')
        printed = re.match(r'([A-Z][^\u2014\u2013]{3,200}?)\.?\s?[\u2014\u2013]+\s?(?=\S)', body)
        if printed and not heading and not re.search(r'\bshall\b|\(1\)', printed[1]):
            heading, body = printed[1].strip(), body[printed.end():]
        out.append((m[1], heading, lay_out(body).strip()))
    return out


def section_order(number):
    """9, 10, 10A, 10AA, 10B, 11."""
    m = re.match(r'(\d+)(.*)', number)
    return (int(m[1]), m[2]) if m else (0, number)


def _goes_last(change, changes):
    """"The first proviso shall be omitted; in the second proviso, ...": provisos are numbered as
    they were before the amending section, so they are removed after its other changes. So is
    a clause when another is inserted "after clause (zl) as so omitted"."""
    if change.what != 'omit_unit' or change.where or not change.path:
        return False
    return change.path[-1][0] in ('proviso', 'Explanation') or any('as so omitted' in c.text and c.path == change.path for c in changes)


def apply(sections, changes, headings=None):
    """Make the changes of one amending section in an Act: `sections` maps a section number to
    {'heading', 'text'}. Returns the new sections, the numbers of those changed, added or
    removed, and the changes that failed with the reason."""
    headings, done, failed = headings or {}, [], []
    sections = {n: {**s, 'text': re.sub(r'[ \t]*\n[ \t]*', '\n', s['text']).strip()} for n, s in sections.items()}
    for c in sorted(changes, key=lambda c: _goes_last(c, changes)):
        try:
            chapter = c.what in ('append', 'insert_unit after') and (not c.path or c.path[0][0] == 'chapter') and c.new.startswith(('CHAPTER', 'PART'))
            if not chapter and (c.what is None or not c.path or c.path[0][0] != 'section'):
                raise Problem('not understood')
            number = None if chapter else c.path[0][1]
            if number and number not in sections:
                raise Problem(f'no section {number}')
            path = [p for p in c.path[1:] if p[0] != 'heading']
            key = 'heading' if ('heading', '') in c.path else 'text'
            if chapter or (c.what in ('replace_unit', 'insert_unit after') and not path and key == 'text'):
                added = new_sections(c.new, headings)
                if c.what == 'replace_unit':
                    del sections[number]
                sections.update({n: {'heading': heading, 'text': text} for n, heading, text in added})
                done += [n for n, _, _ in added]
                continue
            if c.what == 'heading':
                sections[number]['heading'] = c.new.rstrip('.')
            elif c.what == 'omit_unit' and not path:
                del sections[number]
            else:
                sections[number][key] = tidy_marks(change_text(sections[number][key], c, path))
                if c.what == 'replace' and not path and _EVERYWHERE.search(c.where):       # so its heading too
                    for words in c.old:
                        sections[number]['heading'] = sections[number]['heading'].replace(words, c.new)
            done.append(number)
        except Problem as problem:
            failed.append((c, str(problem)))
    return dict(sorted(sections.items(), key=lambda item: section_order(item[0]))), done, failed
