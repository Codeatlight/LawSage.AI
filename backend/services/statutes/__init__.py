"""Find the sections of Indian law that answer a question.

Two searches are combined: keyword search (BM25), which is good at exact terms such as
"cheque" or "RTI", and meaning-based search (embeddings), which finds a section when the
question uses different words from the law. Their rankings are merged with reciprocal rank
fusion. Build the index first with `python -m services.statutes.build`; without it,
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


class Library:
    """Sections of law with a keyword index and, optionally, embedding vectors."""

    def __init__(self, sections, vectors=None, embed_query=None):
        self.sections = sections
        self.vectors = vectors
        self.embed_query = embed_query
        self.counts = [Counter(words(s['label'] + ' ' + s['text'])) for s in sections]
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

    def find(self, question, k=TOP_K):
        """Return up to k sections, best first, or [] when nothing in the library is close."""
        if not self.sections:
            return []
        score = Counter()
        if self.vectors is not None and self.embed_query is not None:
            import numpy as np
            sims = self.vectors @ np.asarray(self.embed_query(question), dtype=np.float32)
            order = np.argsort(-sims)[:POOL]
            if sims[order[0]] < MIN_SIMILARITY:
                return []
            for rank, i in enumerate(order):
                score[int(i)] += 1 / (RRF_K + rank)
        for rank, i in enumerate(self.keyword_ranking(question)):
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


def find(question, k=TOP_K):
    return library().find(question, k)
