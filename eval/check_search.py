"""Check the law search on its own, without the model that answers.

For each question with a "sections" list, it reports whether one of those sections is among
those the chat hands to the model (SECTIONS in backend/services/chat.py). Run from backend/ after building the law library:

    python ../eval/check_search.py                      # search_questions.json, no requests
    python ../eval/check_search.py fresh_questions.json
    python ../eval/check_search.py --terms search_test_questions.json

--terms also asks GROQ_SEARCH_MODEL for each question's legal terms, as the chat does: one
request per question, from that model's daily limit (100 on Groq's free tier). Keep to about
5 a minute; faster than that, Groq refuses some, and the backup model is asked instead.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'backend'))
from services import chat, statutes  # noqa: E402


def check(path, lib, use_terms=False, show=True):
    items = [q for q in json.load(open(path, encoding='utf-8')) if q.get('sections')]
    found = 0
    for item in items:
        terms = ''
        if use_terms:
            from services.statutes.terms import legal_terms
            terms = legal_terms(item['question']) or ''
            time.sleep(12)
        hits = lib.find(item['question'], k=chat.SECTIONS, terms=terms)
        wants = [w.lower() for w in item['sections']]
        rank = next((i + 1 for i, s in enumerate(hits)
                     if any(s['label'].lower().startswith(w) for w in wants)), None)
        found += bool(rank)
        if show:
            print(f"{'OK  ' if rank else 'MISS'} {str(rank or '-'):>2} {item['id']:<24}"
                  + ('' if rank else f" got: {hits[0]['label'][:70] if hits else 'nothing'}"))
    print(f'{os.path.basename(path)}: right section among the {chat.SECTIONS} for {found}/{len(items)}')
    return found, len(items)


if __name__ == '__main__':
    args = sys.argv[1:]
    use_terms = '--terms' in args
    names = [a for a in args if a != '--terms'] or ['search_questions.json']
    if use_terms:
        try:
            from dotenv import load_dotenv
            load_dotenv(os.path.join(HERE, '..', 'backend', '.env'))
        except ImportError:
            pass
    lib = statutes.library()
    if not lib.sections:
        sys.exit('The law library is not built. Run: python -m services.statutes.build')
    for name in names:
        check(name if os.path.isabs(name) else os.path.join(HERE, name), lib, use_terms)
