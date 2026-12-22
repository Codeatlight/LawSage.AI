"""Download the law text, bring the older Acts up to date and build LawSage's search index.

Run once from the backend folder (takes about 10 minutes, mostly the embedding step):

    python -m services.statutes.build

It writes everything to backend/law_data/ (not committed):
    downloads/          the source files, downloaded once
    sections.jsonl.gz   one line per section: key, label, text
    vectors.npy         one embedding per section, for meaning-based search
    meta.json           sources, counts and the embedding model
"""
import gzip
import hashlib
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from itertools import groupby

from services.statutes import heading, searched, sources

BACKEND = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.getenv('LAW_DATA_DIR') or os.path.join(BACKEND, 'law_data')
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
MAX_SECTION_CHARS = 60000      # whole sections: a list of definitions or a table of tax rates can be 40 pages
# A section heading in the official PDFs: "58. Person arrested not to be detained more than twenty-four hours.—"
# Amended ones have a footnote mark ("2[226. Power", "368. 1[Power"), long ones wrap onto a second or
# third line, and the dash can be an em dash, an en dash, a drawn line or unreadable. Footnotes are
# numbered too ("5. Ins. by s. 2, ibid."). They end a page, so a heading may not run past the page
# break (\f) into the next page's first heading.
PDF_HEADING = (r'\n(?:\d*\*?\[)?(\d{1,3}[A-Z]{0,2})\. (?!(?:Subs|Ins|Added|Omitted|Rep)\.? by )(?:\d*\[)?'
               r'([A-Z][^\n\f]{3,160}?(?:\n[^\n\f]{1,160}?){0,2})\]?\.\]?\s*(?:\ufffd|\u2013|\u2014|\u23af|-)')
# What follows the heading of a section that is no longer law: "...of the Union.—Omitted by the Constitution..."
NO_LONGER_LAW = re.compile(r'\s*\[?(?:Omitted|Rep\.|Repealed)')
# A row of the Limitation Act's Schedule: "19. For money payable for money lent."
SCHEDULE_ROW = (r'\n(\d{1,3})\. ((?:For|By|Under|To|Against|Like|Any|Upon|In|On|From|\(a\) On|Other suits|Suit during|Appeal from)'
                r'[^\n]{3,120})')
# Where an Act's Schedules start. The contents pages name them first, so the second match is
# the real start. Schedule paragraphs are numbered too and would replace the real sections.
SCHEDULES = r'\n(?:\d+\[)?(?:THE )?(?:FIRST )?SCHEDULE\b'


# What the open-laws copy leaves in a section: marks where words were omitted ("5***", "3* * *"),
# and the heading of the Chapter that follows it.
OMISSION_MARK = re.compile(r'\d*\*{3,}|(?:\d+ ?)?\*(?: \*){2,}(?: ?;)?')
NEXT_CHAPTER = re.compile(r'\n\s*(?:CHAPTER|PART) [IVXLC]+[A-Z]*\b[^;]{0,220}\Z')


def section(title, kind, number, name, text):
    """One section of the library. `kind` starts its key: s., Art. or, for the Limitation Act's Schedule, Article."""
    word = 'section' if kind == 's.' else 'article'
    return {'key': f'{title}|{kind}{number}', 'label': f'{title}, {word} {number}: {name}'.strip().rstrip(':'), 'text': text}


def clean(text):
    """Remove footnote marks, page breaks, and the 'India Code' watermark that PDF reading
    turns into lines of single letters."""
    text = drop_watermark(re.sub(r'\d+\[|\]|\ufffd', ' ', text.replace('\f', '')))
    return re.sub(r'[ \t]+', ' ', text).strip()


def drop_watermark(text):
    return '\n'.join(line for line in text.split('\n') if len(line.strip()) > 1)


def is_dead(section):
    """A section that only says it was repealed or omitted: it has no law in it, and its
    short text would rank highly in keyword search."""
    return bool(re.search(r'\[?(repealed|omitted)\.?\]?\.?\s*$', section['label'], re.I)) or len(section['text']) < 40


def download(url, path):
    """Download a file once. If its SHA-256 is known (sources.SHA256), any other file is refused."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    print('Downloading', url, flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    expected = sources.SHA256.get(url)
    try:
        response = urllib.request.urlopen(request, timeout=300)
    except urllib.error.URLError as error:
        if not (expected and isinstance(error.reason, ssl.SSLCertVerificationError)):
            raise
        # The site's certificate cannot be checked, so the file is: by its SHA-256, below.
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        response = urllib.request.urlopen(request, timeout=300, context=context)
    digest = hashlib.sha256()
    with response, open(path + '.part', 'wb') as out:
        while chunk := response.read(1 << 16):
            digest.update(chunk)
            out.write(chunk)
    if expected and digest.hexdigest() != expected:
        os.remove(path + '.part')
        raise ValueError(f'{url} is not the file LawSage was built with (its SHA-256 differs), so it was not used.')
    os.replace(path + '.part', path)
    return path


def central_acts(path):
    """Sections of the key Central Acts in the open-laws dataset (repealed Acts left out)."""
    docs = []
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            act = json.loads(line)
            if str(act.get('is_repealed')).lower() == 'true' or not sources.is_key_act(act['title']):
                continue
            title = sources.tidy_title(act['title'])
            for s in act.get('sections') or []:
                if not s.get('full_text'):
                    continue
                num = (s.get('section_number') or '').replace('Section', '').strip(' .')
                text = NEXT_CHAPTER.sub('', OMISSION_MARK.sub('', clean(s['full_text'])))
                inside = sources.SWALLOWED.get(f'{title}|s.{num}')
                if inside:
                    text, rest = re.split(rf'\n[\d \[]*{inside}\. ', text, maxsplit=1)
                docs.append(section(title, 's.', num, s.get('heading') or '', text))
                if inside:
                    docs.append(section(title, 's.', inside, *re.split(r'\.\s?[\u2014\u2013-]+', rest, maxsplit=1)))
    return docs


def not_watermark(obj):
    """India Code prints "India Code" down each page in large grey letters. Read with the
    text, its letters land inside words ("Safedty", "ana employee"), so they are dropped."""
    if obj.get('object_type') != 'char' or obj.get('size', 0) < 20:
        return True
    color = obj.get('non_stroking_color')
    return not (isinstance(color, (tuple, list)) and len(color) in (1, 3) and 0.3 < min(color) and max(color) < 0.9)


# "104 THE CONSTITUTION OF INDIA" or "THE CONSTITUTION OF INDIA 105", over "(Part VI.\u2014The States)".
RUNNING_HEAD = re.compile(r'\A(?:\d+ THE CONSTITUTION OF INDIA|THE CONSTITUTION OF INDIA \d+)\n\([^\n]*\)\n')


def drop_page_number(text):
    """One page's text without its page number, which would land in the middle of a sentence
    ("fifteen days 45 average pay"). India Code prints it alone on the last line; the
    Constitution mostly has it in a running head instead."""
    head = RUNNING_HEAD.match(text)
    return text[head.end():] if head else re.sub(r'(?:\A|\n)\d{1,3}\Z', '', text)


def pdf_text(pdf_path):
    txt_path = pdf_path[:-4] + '.txt'
    if not os.path.exists(txt_path):
        import pdfplumber
        print('Reading', os.path.basename(pdf_path), flush=True)
        with pdfplumber.open(pdf_path) as pdf:
            text = '\f\n'.join(drop_page_number(page.filter(not_watermark).extract_text() or '') for page in pdf.pages)
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(text)
    with open(txt_path, encoding='utf-8') as f:
        return f.read()


def body(text):
    """The Act without its Schedules."""
    schedules = list(re.finditer(SCHEDULES, text))
    return text[:schedules[1].start()] if len(schedules) > 1 else text


def split_sections(text, title, pattern, kind, start_marker=None, max_chars=MAX_SECTION_CHARS):
    """Cut an Act's text at each heading. The contents pages list the same headings first;
    the later copy (the real section) replaces them."""
    text = '\n' + drop_watermark(text)   # a stray letter can sit inside a wrapped heading
    if start_marker:
        text = text[text.find(start_marker):]
    else:
        text = body(text)
    found = list(re.finditer(pattern, text))
    docs = {}
    for i, m in enumerate(found):
        if NO_LONGER_LAW.match(text, m.end()):
            continue
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        docs[m.group(1)] = section(title, kind, m.group(1), ' '.join(clean(m.group(2)).split()), clean(text[m.start():end])[:max_chars])
    return list(docs.values())


def with_notes(docs):
    """Say first, before its text, when what a section prints is not the law any more (sources.NOTES)."""
    for d in docs:
        if d['key'] in sources.NOTES:
            d['text'] = f"Note: {sources.NOTES[d['key']]}\n{d['text']}"
    lost = sources.NOTES.keys() - {d['key'] for d in docs}
    if lost:
        print('Notes for sections that were not found:', ', '.join(sorted(lost)), flush=True)
    return docs


def official_acts(folder):
    docs = []
    for name, (title, _) in sources.OFFICIAL_PDFS.items():
        text = pdf_text(download(sources.OFFICIAL_URLS[name], os.path.join(folder, name + '.pdf')))
        for printed, meant in sources.MISPRINTS.get(name, []):
            text = text.replace(printed, meant)
        if name == 'limitation':
            docs += split_sections(text, title, SCHEDULE_ROW, 'Article ', start_marker='THE SCHEDULE', max_chars=900)
        else:
            docs += split_sections(text, title, PDF_HEADING, 'Art.' if name == 'constitution' else 's.')
    return docs


def gazette_acts(folder):
    """Acts read from the Gazette of India. Reading the layout takes a few minutes, so the
    sections are saved next to the PDF."""
    from services.statutes import gazette
    docs = []
    for name, (title, url, last_section) in sources.GAZETTE_PDFS.items():
        pdf_path = download(url, os.path.join(folder, name + '.pdf'))
        cached = pdf_path[:-4] + '.sections.json'
        if os.path.exists(cached):
            with open(cached, encoding='utf-8') as f:
                found = json.load(f)
        else:
            print('Reading', os.path.basename(pdf_path), '(a few minutes)', flush=True)
            found = gazette.sections(pdf_path, last_section)
            with open(cached, 'w', encoding='utf-8') as f:
                json.dump(found, f, ensure_ascii=False)
        docs += [section(title, 's.', s['num'], s['heading'], '\n'.join(' '.join(line.split()) for line in s['text'].split('\n'))) for s in found]
    return docs


def amending_act(by, numbers, folder):
    """The sections wanted of an Act that changes other Acts, as {number: text}, and the headings
    of the new sections in them. Read from its Gazette PDF once and saved next to it."""
    from services.statutes import changes, gazette
    source = changes.SOURCES[by]
    pdf_path = download(changes.GAZETTE.format(source.file), os.path.join(folder, f"change-{source.file.replace('/', '-')}.pdf"))
    cached = pdf_path[:-4] + '.sections.json'
    saved = {}
    if os.path.exists(cached):
        with open(cached, encoding='utf-8') as f:
            saved = json.load(f)
    if saved.get('numbers') != numbers:
        print('Reading', source.title, flush=True)
        texts, headings = gazette.amending_sections(pdf_path, numbers, source.pages, source.column)
        saved = {'numbers': numbers, 'texts': texts, 'headings': headings}
        with open(cached, 'w', encoding='utf-8') as f:
            json.dump(saved, f, ensure_ascii=False)
    for wrong, right in changes.MISPRINTS.items():
        saved['texts'] = {n: text.replace(wrong, right) for n, text in saved['texts'].items()}
    return {int(n): text for n, text in saved['texts'].items()}, saved['headings']


def up_to_date(docs, folder):
    """Carry out what Parliament has changed since the copies were made (changes.py). Each changed
    section says first which Act changed it last. Instructions that could not be carried out are
    printed, except those known to have nothing to change here."""
    from services.statutes import amend, changes
    wanted = {}
    for update in changes.UPDATES:
        wanted.setdefault(update.by, set()).update(changes.parts(update.sections))
    amending = {by: amending_act(by, sorted(numbers), folder) for by, numbers in wanted.items()}

    out = []
    for title, copies in groupby(docs, key=lambda d: d['key'].split('|')[0]):
        copies = list(copies)
        updates = [u for u in changes.UPDATES if u.act == title]
        if not updates:
            out += copies
            continue
        kind = 'Art.' if '|Art.' in copies[0]['key'] else 's.'
        older = {d['key'].split('|' + kind)[1]: {'heading': heading(d['label']), 'text': d['text']} for d in copies}
        for key, (printed, meant) in changes.SLIPS.items():
            if key.startswith(f'{title}|'):
                slip = older[key.split('|' + kind)[1]]
                slip['text'] = slip['text'].replace(printed, meant)
        sections, changed_by = older, {}
        for update in updates:
            texts, headings = amending[update.by]
            for number, parts in changes.parts(update.sections).items():
                todo = [c for c in amend.read(texts[number])
                        if any(c.item.startswith(part) for part in parts) and not changes.left_out(update.by, number, c.item)]
                todo += amend.read(changes.IN_OTHER_WORDS.get((update.by, number), ''))
                sections, done, failed = amend.apply(sections, todo, headings)
                changed_by.update(dict.fromkeys(done, update))
                for change, why in failed:
                    if not any(words in change.text for words in changes.NOTHING_TO_CHANGE):
                        print(f'{title}: not changed by section {number} of {update.by} ({why}): {change.text[:200]}', flush=True)
        for number, s in older.items():         # a removed section stays if there is something to say about it
            if number not in sections and f'{title}|{kind}{number}' in sources.NOTES:
                sections[number] = s
                changed_by.pop(number, None)
        for number, s in sections.items():
            text = s['text']
            if number in changed_by:
                update = changed_by[number]
                since = f', from {update.since}' if update.since else ''
                text = f'Last changed by {changes.SOURCES[update.by].title}{since}.\n{text}'
            out.append(section(title, kind, number, s['heading'], text))
        print(f'{title}: {sum(n in sections for n in changed_by)} sections brought up to date, {len(older.keys() - sections.keys())} removed', flush=True)
    return out


def embed(docs):
    import numpy as np
    from fastembed import TextEmbedding
    model = TextEmbedding(EMBED_MODEL, cache_dir=os.path.join(DATA_DIR, 'model'))
    texts = [f"{d['label']}\n{searched(d['text'])[:1500]}" for d in docs]
    print(f'Embedding {len(texts)} sections (5 to 20 minutes, depending on the processor)...', flush=True)
    # A batch takes as long as its longest text, so texts of about the same length go together.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    found = np.array(list(model.embed([texts[i] for i in order], batch_size=8)), dtype=np.float32)
    vectors = np.empty_like(found)
    vectors[order] = found
    return vectors


def main():
    import numpy as np
    from services.statutes import changes
    started = time.time()
    folder = os.path.join(DATA_DIR, 'downloads')
    os.makedirs(folder, exist_ok=True)
    docs = central_acts(download(sources.OPEN_LAWS_URL, os.path.join(folder, 'open-laws.jsonl.gz')))
    docs += official_acts(folder)
    docs += gazette_acts(folder)
    docs = [d for d in docs if d['key'].split('|')[0] not in sources.REPLACED]
    docs = [{**d, 'text': d['text'][:MAX_SECTION_CHARS]} for d in up_to_date(docs, folder)]
    docs = with_notes([d for d in docs if not is_dead(d)])
    acts = sorted({d['key'].split('|')[0] for d in docs})
    print(f'{len(docs)} sections from {len(acts)} Acts', flush=True)

    vectors = embed(docs)
    with gzip.open(os.path.join(DATA_DIR, 'sections.jsonl.gz'), 'wt', encoding='utf-8') as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    np.save(os.path.join(DATA_DIR, 'vectors.npy'), vectors)
    with open(os.path.join(DATA_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'sections': len(docs), 'acts': acts, 'embed_model': EMBED_MODEL,
                   'open_laws_revision': sources.OPEN_LAWS_REVISION, 'official_pdfs': sources.OFFICIAL_URLS,
                   'gazette_pdfs': {name: url for name, (_, url, _) in sources.GAZETTE_PDFS.items()},
                   'changes': {by: changes.GAZETTE.format(source.file) for by, source in changes.SOURCES.items()},
                   'replaced': sources.REPLACED,
                   'built': time.strftime('%Y-%m-%d %H:%M')}, f, indent=1)
    print(f'Done in {round((time.time() - started) / 60, 1)} minutes. Index saved in {DATA_DIR}')


if __name__ == '__main__':
    sys.exit(main())
