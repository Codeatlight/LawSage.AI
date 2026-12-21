"""Cut an Act into sections as the Gazette of India prints it.

The Gazette copy has no contents pages and prints each section's heading in the margin
beside the text ("Charge of income-tax." next to "4.(1) Where any Central Act..."), so the
heading-based splitting in build.py does not work on it. Here the words of each page are
sorted by where they sit: the margin gives the headings, the middle column the text.
"""
import re

LEFT, RIGHT = 100, 485          # margin notes sit left of LEFT or right of RIGHT (in points)
INDENT = (128, 175)             # where a section number can start in the text column
CITATION = re.compile(r'\b\d+\s*of\s*\d{4}\.?')       # "21 of 1860." beside the Act it names
START = re.compile(r'^(\d{1,3})\.?\s?(?=\(1\)|[A-Z\u201c(])')   # "173For": the dot can be missing
SCHEDULE = re.compile(r'^(?:THE\s+[A-Z]+\s+SCHEDULE|SCHEDULE\s+[IVX]+)\b')


def page_lines(page):
    rows = {}
    for w in page.extract_words():
        if w['top'] < 50:       # the running head: "THE GAZETTE OF INDIA EXTRAORDINARY"
            continue
        side = 'margin' if (w['x0'] < LEFT or w['x0'] >= RIGHT) else 'main'
        rows.setdefault((side, round(w['top'] / 3)), []).append(w)
    out = []
    for (side, _), words in rows.items():
        words.sort(key=lambda w: w['x0'])
        out.append((side, words[0]['top'], words[0]['x0'], ' '.join(w['text'] for w in words)))
    return sorted(out, key=lambda r: r[1])


def margin_notes(margin):
    """Margin lines close together make one note. Act citations are dropped."""
    found, current = [], None
    for _, top, _, text in margin:
        if current and top - current[1] < 16:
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


def sections(pdf_path, last_section):
    """[{'num', 'heading', 'text'}] for sections 1 to last_section, Schedules left out."""
    import pdfplumber
    lines, starts = [], []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            rows = page_lines(page)
            notes = margin_notes([r for r in rows if r[0] == 'margin'])
            for side, top, x0, text in rows:
                if side != 'main':
                    continue
                m = START.match(text)
                if m and INDENT[0] <= x0 <= INDENT[1] and int(m.group(1)) <= last_section:
                    beside = [note for note_top, note in notes if -20 < note_top - top < 14]
                    starts.append((len(lines), int(m.group(1)), beside[0] if beside else ''))
                lines.append(text)
    run = longest_run(starts)
    docs = []
    for k, (at, num, heading) in enumerate(run):
        if k + 1 < len(run):
            end = run[k + 1][0]
        else:
            end = next((i for i in range(at + 1, len(lines)) if SCHEDULE.match(lines[i])), len(lines))
        docs.append({'num': str(num), 'heading': heading.rstrip('.'), 'text': '\n'.join(lines[at:end])})
    return docs
