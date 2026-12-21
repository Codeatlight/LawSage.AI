"""Download the law text and build LawSage's search index.

Run once from the backend folder (takes about 10 minutes, mostly the embedding step):

    python -m services.statutes.build

It writes everything to backend/law_data/ (not committed):
    downloads/          the source files, downloaded once
    sections.jsonl.gz   one line per section: key, label, text
    vectors.npy         one embedding per section, for meaning-based search
    meta.json           sources, counts and the embedding model
"""
import gzip
import json
import os
import re
import sys
import time
import urllib.request

from services.statutes import sources

BACKEND = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.getenv('LAW_DATA_DIR') or os.path.join(BACKEND, 'law_data')
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
MAX_SECTION_CHARS = 12000      # whole sections: the punishment is often near the end
# A section heading in the official PDFs: "58. Person arrested not to be detained more than twenty-four hours.—"
# Amended ones start with a footnote mark ("2[226."), long ones wrap onto a second line, and the
# dash can be an em dash, an en dash or unreadable.
PDF_HEADING = r'\n(?:\d*\*?\[)?(\d{1,3}[A-Z]?)\. ([A-Z][^\n]{3,160}?(?:\n[^\n]{1,160}?)?)\.\s*(?:\ufffd|\u2013|\u2014|-)'
# A row of the Limitation Act's Schedule: "19. For money payable for money lent."
SCHEDULE_ROW = r'\n(\d{1,3})\. ((?:For|By|Under|To|Against|Like|Any|Upon|In)[^\n]{3,120})'
# Where an Act's Schedules start. The contents pages name them first, so the second match is
# the real start. Schedule paragraphs are numbered too and would replace the real sections.
SCHEDULES = r'\n(?:\d+\[)?(?:THE )?(?:FIRST )?SCHEDULE\b'


def clean(text):
    """Remove footnote marks, and the 'India Code' watermark that PDF reading turns into
    lines of single letters."""
    text = drop_watermark(re.sub(r'\d+\[|\]|\ufffd', ' ', text))
    return re.sub(r'[ \t]+', ' ', text).strip()


def drop_watermark(text):
    return '\n'.join(line for line in text.split('\n') if len(line.strip()) > 1)


def is_dead(section):
    """A section that only says it was repealed or omitted: it has no law in it, and its
    short text would rank highly in keyword search."""
    return bool(re.search(r'\[?(repealed|omitted)\.?\]?\.?\s*$', section['label'], re.I)) or len(section['text']) < 40


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    print('Downloading', url, flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'LawSage.AI setup'})
    with urllib.request.urlopen(request, timeout=300) as response, open(path + '.part', 'wb') as out:
        while chunk := response.read(1 << 16):
            out.write(chunk)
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
                docs.append({'key': f'{title}|s.{num}', 'label': f"{title}, section {num}: {s.get('heading') or ''}".strip(),
                             'text': clean(s['full_text'])[:MAX_SECTION_CHARS]})
    return docs


def not_watermark(obj):
    """India Code prints "India Code" down each page in large grey letters. Read with the
    text, its letters land inside words ("Safedty", "ana employee"), so they are dropped."""
    if obj.get('object_type') != 'char' or obj.get('size', 0) < 20:
        return True
    color = obj.get('non_stroking_color')
    return not (isinstance(color, (tuple, list)) and len(color) in (1, 3) and 0.3 < min(color) and max(color) < 0.9)


def pdf_text(pdf_path):
    txt_path = pdf_path[:-4] + '.txt'
    if not os.path.exists(txt_path):
        import pdfplumber
        print('Reading', os.path.basename(pdf_path), flush=True)
        with pdfplumber.open(pdf_path) as pdf:
            text = '\n'.join((page.filter(not_watermark).extract_text() or '') for page in pdf.pages)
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
    word = 'section' if kind == 's.' else 'article'
    docs = {}
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        key = f'{title}|{kind}{m.group(1)}'
        docs[key] = {'key': key, 'label': f"{title}, {word} {m.group(1)}: {' '.join(m.group(2).split())}",
                     'text': clean(text[m.start():end])[:max_chars]}
    return list(docs.values())


def official_acts(folder):
    docs = []
    for name, (title, _) in sources.OFFICIAL_PDFS.items():
        text = pdf_text(download(sources.OFFICIAL_URLS[name], os.path.join(folder, name + '.pdf')))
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
        for s in found:
            key = f"{title}|s.{s['num']}"
            docs.append({'key': key, 'label': f"{title}, section {s['num']}: {s['heading']}".strip().rstrip(':'),
                         'text': clean(s['text'])[:MAX_SECTION_CHARS]})
    return docs


def embed(docs):
    import numpy as np
    from fastembed import TextEmbedding
    model = TextEmbedding(EMBED_MODEL, cache_dir=os.path.join(DATA_DIR, 'model'))
    texts = [f"{d['label']}\n{d['text'][:1500]}" for d in docs]
    print(f'Embedding {len(texts)} sections (about 10 minutes on a laptop CPU)...', flush=True)
    vectors = np.array(list(model.embed(texts, batch_size=64)), dtype=np.float32)
    return vectors


def main():
    import numpy as np
    started = time.time()
    folder = os.path.join(DATA_DIR, 'downloads')
    os.makedirs(folder, exist_ok=True)
    docs = central_acts(download(sources.OPEN_LAWS_URL, os.path.join(folder, 'open-laws.jsonl.gz')))
    docs += official_acts(folder)
    docs += gazette_acts(folder)
    docs = [d for d in docs if not is_dead(d) and d['key'].split('|')[0] not in sources.REPLACED]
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
                   'replaced': sources.REPLACED,
                   'built': time.strftime('%Y-%m-%d %H:%M')}, f, indent=1)
    print(f'Done in {round((time.time() - started) / 60, 1)} minutes. Index saved in {DATA_DIR}')


if __name__ == '__main__':
    sys.exit(main())
