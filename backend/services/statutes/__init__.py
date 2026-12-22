"""Find the sections of Indian law that answer a question.

Two searches are combined: keyword search (BM25), which is good at exact terms such as
"cheque" or "RTI", and meaning-based search (embeddings), which finds a section when the
question uses different words from the law. A third ranking puts first the sections whose heading
appears in the question. The rankings are merged with reciprocal rank fusion. Before
searching, everyday words get the legal terms the Acts use (see glossary.py). Build the index first with `python -m services.statutes.build`; without it,
`find()` returns no sections and chat answers without law text, as in v2.0.
"""
import gzip
import json
import logging
import math
import os
import re
import threading
from collections import Counter

from services.statutes.glossary import expand

TOP_K = 8                # sections given to the model
POOL = 100               # candidates taken from each search before merging
RRF_K = 60
# Below this similarity, even the closest section is unrelated to the question
# (relevant questions score about 0.72 to 0.85).
MIN_SIMILARITY = float(os.getenv('LAW_MIN_SIMILARITY', '0.62'))

STOP = set('the a an of to in for and or is be by on under within what how many does do must at as india '
           'indian law act long time after before can'.split())


def words(text):
    return [w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in STOP]


def heading(label):
    """'The Bharatiya Nyaya Sanhita, 2023, section 303: Theft' -> 'Theft'."""
    return label.split(': ', 1)[1] if ': ' in label else ''


_NOT_SEARCHED = re.compile(r'^(?:Last changed by|Note: This Part) [^\n]*\n', re.M)


def searched(text):
    """A section as the search reads it. The build puts lines before some sections: a note on that
    section helps to find it, but the line on what changed it last and a note about its whole
    Part are for the answer only. In a search they would make unrelated sections look alike."""
    return _NOT_SEARCHED.sub('', text)


class Library:
    """Sections of law with a keyword index and, optionally, embedding vectors."""

    def __init__(self, sections, vectors=None, embed_query=None):
        self.sections = sections
        self.vectors = vectors
        self.embed_query = embed_query
        self.headings = [set(words(heading(s['label']))) for s in sections]
        self.counts = [Counter(words(s['label'] + ' ' + searched(s['text']))) for s in sections]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.df = Counter(w for c in self.counts for w in c)
        self.avg_length = (sum(self.lengths) / len(sections)) if sections else 1

    def keyword_ranking(self, question, n=POOL):
        terms = words(question)
        N = len(self.sections)
        idf = {w: math.log(1 + (N - self.df[w] + .5) / (self.df[w] + .5)) for w in set(terms) if w in self.df}
        scores = []
        for i, c in enumerate(self.counts):
            s = 0.0
            for w in terms:
                if w in c:
                    s += idf[w] * c[w] * 2.2 / (c[w] + 1.2 * (.25 + .75 * self.lengths[i] / self.avg_length))
            if s:
                scores.append((s, i))
        return [i for _, i in sorted(scores, reverse=True)[:n]]

    def heading_ranking(self, question, n=POOL):
        """Sections whose whole heading is in the question ("theft", "specific performance of a
        contract"), longest heading first. Long sections such as BNS 303 (Theft) rank low in
        keyword search because their illustrations repeat other words."""
        asked = set(words(question))
        found = [(len(h), i) for i, h in enumerate(self.headings) if h and h <= asked]
        return [i for _, i in sorted(found, reverse=True)[:n]]

    def find(self, question, k=TOP_K, terms=''):
        """Return up to k sections, best first, or [] when nothing in the library is close.
        terms: legal terms for the question from terms.legal_terms(), searched with it."""
        if not self.sections:
            return []
        search = expand(question) + ('\n' + terms if terms else '')
        score = Counter()
        if self.vectors is not None and self.embed_query is not None:
            import numpy as np

            def similarity(text):
                return self.vectors @ np.asarray(self.embed_query(text), dtype=np.float32)

            sims = similarity(search)
            # Judge closeness on the user's own words: the glossary's terms would make
            # off-topic questions ("a good sentence", "a judge on MasterChef") look legal.
            # Short everyday questions ("he grabbed my chain") can score low, so terms from
            # the search model, which answers NONE for questions not about law, also count.
            own = sims if search == question else similarity(question)
            if own.max() < MIN_SIMILARITY and not terms:
                return []
            for rank, i in enumerate(np.argsort(-sims)[:POOL]):
                score[int(i)] += 1 / (RRF_K + rank)
        for ranking in (self.keyword_ranking(search), self.heading_ranking(search)):
            for rank, i in enumerate(ranking):
                score[i] += 1 / (RRF_K + rank)
        return [self.sections[i] for i, _ in score.most_common(k)]


_library = None
_lock = threading.Lock()


def data_dir():
    from services.statutes.build import DATA_DIR
    return DATA_DIR


def load(folder=None):
    """Load the built index from backend/law_data/. Returns an empty Library if it isn't built."""
    folder = folder or data_dir()
    path = os.path.join(folder, 'sections.jsonl.gz')
    if not os.path.exists(path):
        logging.warning('No law library at %s; answers will not be checked against law text. '
                        'Build it with: python -m services.statutes.build', folder)
        return Library([])
    import numpy as np
    from fastembed import TextEmbedding
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        sections = [json.loads(line) for line in f]
    with open(os.path.join(folder, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    model = TextEmbedding(meta['embed_model'], cache_dir=os.path.join(folder, 'model'))
    vectors = np.load(os.path.join(folder, 'vectors.npy'))
    logging.info('Law library loaded: %d sections from %d Acts', len(sections), len(meta['acts']))
    return Library(sections, vectors, lambda q: next(iter(model.query_embed([q]))))


def library():
    global _library
    with _lock:
        if _library is None:
            _library = load()
        return _library


def available():
    """True when the law library has been built."""
    return bool(library().sections)


def find(question, k=TOP_K, terms=''):
    return library().find(question, k, terms)
