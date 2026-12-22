"""Cut an Act into sections as the Gazette of India prints it.

The Gazette copy has no contents pages and prints each section's heading in the margin
beside the text ("Charge of income-tax." next to "4.(1) Where any Central Act..."), so the
heading-based splitting in build.py does not work on it. Here the words of each page are
sorted by where they sit: the margin gives the headings, the middle column the text.
"""
import re

LEFT, RIGHT = 108, 485          # margin notes sit left of LEFT or right of RIGHT (in points)
INDENT = (128, 178)             # where a section number can start in the text column
CITATION = re.compile(r'\b\d+\s*of\s*\d{4}\.?')       # "21 of 1860." beside the Act it names
START = re.compile(r'^(\d{1,3}) ?\.?\s?(?=\(1\)|[A-Z\u201c(])')   # "29 . (1)", or "173For": the dot can be missing
SCHEDULE = re.compile(r'^(?:THE\s+[A-Z]+\s+SCHEDULE|SCHEDULE\s+[IVX]+)\b')


def page_words(pdf_path, pages, with_tables=True):
    """The words of the pages first..last (counted from 0) with their place and type size. The
    gaps between words are narrow in justified lines, so x_tolerance is half the usual: with
    more, words run together ("Ifthe property"). Each row of a ruled table comes as one word,
    "4. | Sale of scrap. | Seller. | 1%": read line by line, its columns would mix."""
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages[pages[0]:pages[1] + 1]:
            words, last_end = [], 0
            for w in page.extract_words(x_tolerance=1.5, extra_attrs=['size']):
                if words and re.fullmatch('[A-Z]', words[-1][0]) and w['text'].isupper() and w['size'] < words[-1][3] and abs(w['x0'] - last_end) < 1.5:
                    words[-1] = (words[-1][0] + w['text'], *words[-1][1:])         # small capitals: "T" and "AX"
                else:
                    words.append((w['text'], w['x0'], w['top'], w['size']))
                last_end = w['x1']
            for table in page.find_tables() if with_tables else []:
                left, top, right, bottom = table.bbox
                inside = [w for w in words if left - 1 < w[1] < right and top - 1 < w[2] < bottom]
                if not inside:
                    continue
                words = [w for w in words if w not in inside]
                for row, cells in zip(table.rows, table.extract(x_tolerance=1.5)):
                    text = ' | '.join(' '.join(c.split()) for c in cells if c is not None)
                    if text.strip(' |'):
                        words.append((text, left, row.bbox[1], inside[0][3]))
            yield words
            page.close()            # a long Act would otherwise fill the memory of a small server


def page_lines(words):
    """A page's lines as (margin or main, top, left, text). Words less than 4 points apart in
    height are one line: a section number can sit a little above or below its line."""
    rows = {'margin': [], 'main': []}
    for text, left, top, size in sorted(words, key=lambda w: w[2]):
        if top < 50:            # the running head: "THE GAZETTE OF INDIA EXTRAORDINARY"
            continue
        side = rows['margin' if left < LEFT or left >= RIGHT - 12 * (size < 9) else 'main']
        if side and top - side[-1][0] < 4:
            side[-1][1].append((left, text))
        else:
            side.append((top, [(left, text)]))
    out = [(side, top, min(row)[0], ' '.join(text for _, text in sorted(row))) for side, lines in rows.items() for top, row in lines]
    return sorted(out, key=lambda r: r[1])


def margin_notes(margin):
    """Margin lines close together make one note; after a full stop, only lines with no extra
    space between them. Act citations are dropped."""
    found, current = [], None
    for _, top, _, text in margin:
        text = CITATION.sub(' ', text.replace('\\', ' ')).strip()      # the other margin can cite an Act at the same height
        if not text or text.isdigit():
            continue
        if current and top - current[1] < (10.5 if current[2].endswith('.') else 16):
            current = [current[0], top, current[2] + ' ' + text]
        else:
            if current:
                found.append(current)
            current = [top, top, text]
    if current:
        found.append(current)
    notes = [(top, ' '.join(CITATION.sub(' ', text).split())) for top, _, text in found]
    return [n for n in notes if n[1]]


def longest_run(starts):
    """Section numbers also start the rows of tables. Keep the longest run of numbers that
    go up one at a time (or two or three, where a section start was not read), preferring
    starts with a heading beside them."""
    best = [(1 + bool(heading), -1) for _, _, heading in starts]
    for j, (_, num, heading) in enumerate(starts):
        for i in range(j):
            score = best[i][0] + 1 + bool(heading)
            if 1 <= num - starts[i][1] <= 3 and score > best[j][0]:
                best[j] = (score, i)
    j = max(range(len(starts)), key=lambda k: best[k][0])
    run = []
    while j >= 0:
        run.append(starts[j])
        j = best[j][1]
    return run[::-1]


BAR = ' | '                     # between the cells of a table row
CAPTION = re.compile(r'(?:T ?ABLE|Table)\W{0,2}')


def whole_rows(lines):
    """A table prints its head again on each page it runs on to, and a row can go on there too:
    drop the one and join the other. Lines are (left, text)."""
    out, seen, went_on = [], set(), False
    for left, text in lines:
        cells = text.split(BAR)
        if len(cells) > 1 and text in seen:
            went_on = True
            continue
        if went_on and len(cells) > 1 and not cells[0] and '' in cells[1:] and out[-1][1].count(BAR) == len(cells) - 1:
            text = BAR.join(f'{a} {b}'.strip() for a, b in zip(out.pop()[1].split(BAR), cells))
        went_on = False
        seen = set() if CAPTION.fullmatch(text) else seen | {text} if len(cells) > 1 else seen
        out.append((left, text))
    return out


STEP = 24                       # the first line of a paragraph starts this much further in (in points)
LABEL = re.compile(r'(?:\d{1,3} ?\.? ?)?\((?:\d{1,3}[A-Z]{0,2}|[a-z]{1,4}|[A-Z]{1,3})\) ?(?:\(\w+\) ?)*(?!(?:and|or|to|of) |[,;()]|$)|Provided |Explanation|Note\b|where\W*$')
STOPS = re.compile(r'(?:[;:,\u2014\u2013](?: ?(?:or|and))?|(?<!Sl)(?<!No)(?<!Nos)\.)$')
NEXT_PART = re.compile(r'(?:\n(?:CHAPTER [IVXLC]+\b|(?:[A-Z]|\d{1,2}) ?\. ?[\u2014\u2013]).*)+\Z')     # "B.\u2014Salaries" after the last section of part A


def paragraphs(lines):
    """A section's printed lines, as (left, text), put together as one line for each sub-section,
    clause, table row and so on. The first line of a paragraph starts further in than the rest
    of it, and words that close a list go back out."""
    near = lambda a, b: abs(a - b) < STEP / 4
    out, edge, first = [], 0, 0
    lines = whole_rows(lines)
    for i, (left, text) in enumerate(lines):
        label = LABEL.match(text)
        if not out or BAR in text or BAR in out[-1] or CAPTION.fullmatch(text):
            new = True
        elif not STOPS.search(out[-1]):         # the sentence goes on, except from a formula to its "where,"
            new = text.startswith('where') and bool(label)
        elif near(left, edge):                  # as far in as the paragraph before it: is it a new one?
            back = i + 1 < len(lines) and near(lines[i + 1][0], left - STEP)
            new = bool(label) and (back or out[-1][-1] != ',') or back and text[:1].isupper()
        else:
            new = bool(label) or not near(left, first) or not text[:1].islower()
        if new:
            out.append(text)
            first, edge = left, left - STEP if label or left > edge else left
        else:
            out[-1] += ' ' + text
            edge = left
    text = re.sub(r'(?<=[a-z])- (?=[a-z])', '-', NEXT_PART.sub('', '\n'.join(out)))
    text = re.sub(r'(?<=[.;:]) (?=Note \d+\. ?[\u2014\u2013])', '\n', text)            # two notes in one row of a table
    return re.sub(r'^(?:\d{1,3} ?\. ?)?(?:\(\w+\) ?){2,}', lambda m: m[0].replace(')(', ') ('), text, flags=re.M)       # (1)(a)


def sections(pdf_path, last_section):
    """[{'num', 'heading', 'text'}] for sections 1 to last_section, Schedules left out."""
    lines, starts = [], []
    for words in page_words(pdf_path, (0, 9999)):
        rows = page_lines(words)
        notes = margin_notes([r for r in rows if r[0] == 'margin'])
        column = min((x0 for side, _, x0, _ in rows if side == 'main'), default=0)
        column -= STEP * (column > INDENT[0] + STEP / 2)        # no line of this page reaches the edge
        for side, top, x0, text in rows:
            if side != 'main':
                continue
            m = START.match(text)
            if m and INDENT[0] <= x0 <= INDENT[1] and int(m.group(1)) <= last_section:
                beside = [(abs(note_top - top), note) for note_top, note in notes if -30 < note_top - top < 20]
                starts.append((len(lines), int(m.group(1)), min(beside)[1] if beside else ''))
            lines.append((x0 - column, text))           # the edge differs from page to page
    run = longest_run(starts)
    docs = []
    for k, (at, num, heading) in enumerate(run):
        if k + 1 < len(run):
            end = run[k + 1][0]
        else:
            end = next((i for i in range(at + 1, len(lines)) if SCHEDULE.match(lines[i][1])), len(lines))
        docs.append({'num': str(num), 'heading': heading.rstrip('.'), 'text': START.sub('', spaced(paragraphs(lines[at:end]))).strip()})
    return docs


# ------------------------------------------------------------------ Acts that change other Acts

MIDDLE = 300                # of a page about 595 points wide


def split_page(words, column=None):
    """One page as (text lines, margin lines), each line a (top, left, text). Margin notes are
    set in smaller type than the Act. Some Acts are a table of changes to many Acts; then
    `column` is the left and right edge of the column with the changes, and the other columns
    make the margin lines."""
    sizes = {}
    for text, _, _, size in words:
        sizes[round(size, 1)] = sizes.get(round(size, 1), 0) + len(text)
    body = max(sizes, key=sizes.get) if sizes else 0
    is_text = (lambda w: column[0] <= w[1] < column[1]) if column else (lambda w: w[3] > body - 0.9)
    rows = []
    for word in sorted(words, key=lambda w: w[2]):
        if rows and word[2] - rows[-1][0] < 4:
            rows[-1][1].append(word)
        else:
            rows.append((word[2], [word]))
    main, side = [], []
    for top, row in rows:
        row.sort(key=lambda w: w[1])
        whole = ' '.join(w[0] for w in row)
        if top < 120 and ('GAZETTE OF INDIA' in whole or re.fullmatch(r'[\d\s()]+|S ?\.? ?\d\] ?E?C?', whole)):
            continue                # the running head, the page number and the numbers of a table's columns
        margin = [w for w in row if not is_text(w)]
        for lines, part in ((main, [w for w in row if is_text(w)]), (side, [w for w in margin if w[1] < MIDDLE]), (side, [w for w in margin if w[1] >= MIDDLE])):
            if part:
                lines.append((top, part[0][1], ' '.join(w[0] for w in part)))
    return main, side


def side_notes(lines):
    """Margin lines joined into notes. A note ends with a full stop or before a gap. The left
    margin comes first: the right one can have a note of its own at the same height."""
    notes = []
    for top, _, text in sorted(lines, key=lambda line: (line[1] >= MIDDLE, line[0])):
        if notes and not notes[-1][2].endswith('.') and top - notes[-1][1] < 14:
            notes[-1] = (notes[-1][0], top, notes[-1][2] + ' ' + text)
        else:
            notes.append((top, top, text))
    return [(first, re.sub(r'(?<=[a-z])- (?=[a-z])', '-', text.rstrip('.'))) for first, _, text in notes
            if not re.match(r'(?:Insertion|Substitution|Amendment|Omission)s? of|(?:Ord\. )?\d+ of \d{4}', text)]


SECTION_START = re.compile(r'(\d{1,3}) ?\. ?(?=\(?[A-Z(])')
TABLE_ROW = re.compile(r'(\d{1,4})\.?(?:\s|$)')           # its number, or the year of the Act it changes
NEW_SECTION = re.compile(r'[\u201c"\u2018\']? ?(\d+(?:-?[A-Z]{1,3})?) ?\. ?(?=[A-Z(\u201c\u2018])')


def amending_sections(pdf_path, wanted, pages, column=None):
    """The wanted sections (or rows of the table) of an Act that changes other Acts, as
    {number: text}, and the headings printed beside the new sections in them."""
    texts, headings, current = {}, {}, None
    table = column and column[0] > 0
    for words in page_words(pdf_path, pages, with_tables=not column):
        main, side = split_page(words, column)
        if table:
            starts = [(top, int(m[1])) for top, left, text in side if left < 135 and (m := TABLE_ROW.match(text))]
        else:
            starts = [(top, int(m[1])) for top, _, text in main if (m := SECTION_START.match(text))]
        notes = [] if table else side_notes(side)
        for top, _, text in main:
            begins = None
            for start, number in starts:
                follows = number in wanted if current is None else number > current if table else number == current + 1
                if abs(start - top) < 4 and follows:
                    begins = current = number
                    texts[current] = []
            if current not in wanted:
                continue
            texts[current].append(text)
            new = NEW_SECTION.match(text)
            beside = [(abs(first - top), note) for first, note in notes if -8 < first - top < 26]
            if new and beside and new[1] != str(begins):
                headings.setdefault(new[1].replace('-', ''), min(beside)[1])
    return {n: _joined(lines) for n, lines in texts.items() if n in wanted}, headings


def spaced(text):
    """The spaces that "7 .In section", "(2)Notwithstanding" and "Explanation2." should have."""
    text = re.sub(r'(?<![\w(])(\d{1,3}[A-Z]{0,3}) ?\. ?(?=\(?[A-Z(])', r'\1. ', text)
    text = re.sub(r'(\((?:\d{1,3}[A-Z]{0,2}|[a-z]{1,4}|[A-Z]{1,3})\))(?=[A-Za-z])', r'\1 ', text)
    return re.sub(r'\bExplanation(?=\d)', 'Explanation ', text)


def _joined(lines):
    """Lines as one text, with a mark around each table row. "sub-" at the end of a line keeps its
    hyphen and loses the space, and section 43-I (printed so to tell the letter from a 1) is
    43I, as in the older Acts."""
    lines = [f'\u2016{text}\u2016' if BAR in text else text for _, text in whole_rows([(0, text) for text in lines])]
    text = re.sub(r'(?<=[a-z])- (?=[a-z])', '-', ' '.join(lines))
    return spaced(re.sub(r'(?<![\w-])(\d{1,3}[A-Z]{0,2})-([IO][A-Z]?)\b', r'\1\2', text))
