"""Find the amounts and lengths of time in an answer that are not in the law text.
(services/fact_check.py uses the same reading of numbers for summaries of documents.)

The law writes "ten thousand rupees" and "twenty-four months" where an answer says "\u20b910,000"
and "2 years", so both are turned into numbers before they are compared. A figure from the
user's own question is not flagged: it is a fact of their case, not a claim about the law.
"""
import re

from services.statutes.citations import plain

_ONES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
         'sixteen seventeen eighteen nineteen').split()
_TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()
_VALUE = {**{w: n for n, w in enumerate(_ONES)}, **{w: 10 * n for n, w in enumerate(_TENS, 2)}}
_SCALE = {'hundred': 100, 'thousand': 1000, 'lakh': 10 ** 5, 'lac': 10 ** 5, 'crore': 10 ** 7}

_WORD = '(?:' + '|'.join(sorted(_VALUE, key=len, reverse=True)) + r')\b'
_SCALES = r'(?:hundred|thousand|lakh|lac|crore)s?\b'
_DIGITS = r'(?:(?<!\d)\d{1,3}(?:(?: \d{3})+|(?: \d{2})+ \d{3})(?!\d)|\d+(?:,\d+)*)(?:\.\d+)?'      # 10,000 or 10 000 or 2 00 000
_SIMPLE = rf'(?:{_DIGITS}|\b{_WORD}(?:[ -]{_WORD})?)'
_SCALED = rf'{_SIMPLE}(?:[ -]?{_SCALES})+'
_NUMBER = rf'(?:{_SCALED} (?:and )?)*(?:{_SCALED}|{_SIMPLE})'          # "one lakh and fifty thousand"

_KIND = r'(?:working|calendar|clear|consecutive|continuous|full|complete|completed|further|additional|more|financial|successive)'
_UNIT = rf'[ -]?(?:{_KIND} )?(?P<{{}}>hour|day|week|fortnight|month|year)s?\b'
_RANGE = r'(?: (?:to|or|and) |(?<=\d) ?- ?)'                             # not the hyphen of "twenty-four"
# One number is tried before two, so that "one hundred and twenty days" is not 100 and 20.
_TIME = re.compile(rf'(?P<number>{_NUMBER}){_UNIT.format("unit")}'
                   rf'|(?P<low>{_NUMBER}){_RANGE}(?P<high>{_NUMBER}){_UNIT.format("unit2")}', re.I)
# "fifteen (15) days", "15 (fifteen) days": contracts write a number twice
_TWICE = re.compile(rf'\(\s*({_NUMBER})\s*\)(?={_UNIT.format("unit")})', re.I)
_CURRENCY = r'(?:\u20b9|\brs\b\.?|\binr\b|\brupees?\b)'
_LAKHS = rf'{_SIMPLE}[ -]?(?:lakh|lac|crore)s?\b(?: (?:and )?{_SCALED})?'  # "1 lakh" is an amount even without "rupees"
_MONEY = re.compile(rf'{_CURRENCY} ?(?P<first>{_NUMBER})(?: ?(?:-|to) ?{_CURRENCY}? ?(?P<second>{_NUMBER}))?'
                    rf'|(?P<rupees>{_NUMBER}) rupees?\b|(?P<low>{_NUMBER}) (?:to|or|and) (?P<high>{_NUMBER}) rupees?\b'
                    rf'|(?P<lakhs>{_LAKHS})', re.I)
_A_UNIT = re.compile(r'\ban? (hour|day|week|fortnight|month|year)\b', re.I)
_ORDINALS = ('first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth '
             'fifteenth sixteenth seventeenth eighteenth nineteenth twentieth').split()
_NTH_DAY = re.compile(rf'\b({"|".join(_ORDINALS)}) day\b', re.I)
_NOT_A_FIGURE = re.compile(r'(?:sections?|articles?|clauses?|rules?|ss?\.|arts?\.)\s*$', re.I)
_HOURS = {'hour': 1, 'day': 24, 'week': 7 * 24, 'fortnight': 14 * 24}


def value(number):
    """'one lakh fifty thousand' -> 150000.0, '2.5 lakh' -> 250000.0, '10,000' -> 10000.0."""
    total = current = 0.0
    biggest = 1
    for word in re.findall(rf'{_DIGITS}|[a-z]+', number.lower()):
        word = word if word in _VALUE else word.rstrip('s')
        if word[0].isdigit():
            current += float(re.sub('[, ]', '', word))
        elif word in _VALUE:
            current += _VALUE[word]
        elif word == 'hundred':
            current = (current or 1) * 100
        elif word in _SCALE:
            if _SCALE[word] > biggest and total:                 # "two thousand crore"
                total = (total + current) * _SCALE[word]
            else:
                total += (current or 1) * _SCALE[word]
            current, biggest = 0.0, max(biggest, _SCALE[word])
    return round(total + current, 2)          # 2.45 lakh is 245000, not 245000.00000000003


def numbers(text):
    """The value of every number in a text, in figures or in words."""
    return {value(n) for n in re.findall(_NUMBER, plain(text, law=True), re.I)}


def _length(number, unit):
    """A length of time in one of two measures that do not mix: hours, or months."""
    n, unit = value(number), unit.lower()
    return ('hours', n * _HOURS[unit]) if unit in _HOURS else ('months', n * (12 if unit == 'year' else 1))


def figures(text, law=False):
    """The amounts and lengths of time in an answer or (law=True) an Act, as {(measure, size): the words used}."""
    text = _TWICE.sub(r' \1', re.sub('[\u2013\u2014]', '-', plain(text, law)))
    found = {}
    for m in _TIME.finditer(text):
        numbers, unit = [n for n in (m['number'], m['low'], m['high']) if n], m['unit'] or m['unit2']
        if m['low'] and _NOT_A_FIGURE.search(text[:m.start()]):              # "section 138 and 15 days"
            numbers = numbers[1:]
        for n in numbers:
            if value(n) <= 1000:                                             # "2023 years": the number of an Act
                found.setdefault(_length(n, unit), m[0] if len(numbers) == 1 and m['number'] else f'{n} {unit}s')
    for m in _MONEY.finditer(text):
        numbers = [n for n in m.groupdict().values() if n]
        if m['low'] and _NOT_A_FIGURE.search(text[:m.start()]):
            numbers = numbers[1:]
        for n in numbers:
            amount = value(n)
            if m['second'] and amount < 100 <= value(m['second']):           # "\u20b91-2 lakh"
                amount *= 10 ** 7 if 'crore' in m['second'].lower() else 10 ** 5 if re.search('lakh|lac', m['second'], re.I) else 1
            found.setdefault(('rupees', amount), m[0] if len(numbers) == 1 and not m['low'] else n)
    return found


def all_figures(text):
    """What a law or a document supports: its figures, "within a month" and "before the seventh day"."""
    return (set(figures(text, law=True)) | {_length('one', m[1]) for m in _A_UNIT.finditer(text)}
            | {('hours', 24 * (_ORDINALS.index(m[1].lower()) + 1)) for m in _NTH_DAY.finditer(text)})


def not_in_law(answer, sections, question=''):
    """The amounts and lengths of time in the answer that are in neither the supplied sections nor
    the question, as written in the answer: ['\u20b920,000', '15 days']."""
    known = all_figures('\n'.join(s['label'] + '\n' + s['text'] for s in sections)) | set(figures(question))
    return [words for figure, words in figures(answer).items() if figure not in known and figure[1]]      # not "\u20b90"
