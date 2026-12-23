"""Check that trimming a long section keeps the wording that answers the question.

The chat sends the model at most PASSAGE_CHARS of a section, and LOWER_CHARS of those further
down the search results (passages() in backend/services/chat.py). Each item in
passage_questions.json has a question, the search terms the small model gave for it, a section
too long to send whole, and the words in it that answer the question. The last line searches as
the chat does and checks the section as it is really sent, for the questions whose section the
search finds. No model and no requests. Run from backend/ after building the law library:

    python ../eval/check_passages.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'backend'))
from services import chat, statutes  # noqa: E402


def flat(text):
    return re.sub(r'\s+', ' ', text).lower()


if __name__ == '__main__':
    lib = statutes.library()
    if not lib.sections:
        sys.exit('The law library is not built. Run: python -m services.statutes.build')
    with open(os.path.join(HERE, 'passage_questions.json'), encoding='utf-8') as f:
        items = json.load(f)
    kept, found, sent_whole = {}, 0, 0
    for item in items:
        text = next(s['text'] for s in lib.sections if s['label'].startswith(item['section']))
        asked = item['question'] + '\n' + item['terms']
        answered = lambda sent: any(flat(words) in flat(sent) for words in item['answer'])
        ok = answered(chat.passage(text, asked))
        kept.setdefault(item['set'], []).append(ok)
        if not ok:
            print(f"LOST {item['id']:<24} {item['section']} \"{item['answer'][0]}\"")
        hits = lib.find(item['question'], k=chat.SECTIONS, terms=item['terms'])
        for hit, sent in zip(hits, chat.passages(hits, asked)):
            if hit['label'].startswith(item['section']):
                found += 1
                sent_whole += answered(sent)
                if not answered(sent):
                    print(f"LOST as sent {item['id']:<16} {item['section']} \"{item['answer'][0]}\"")
    for name, results in kept.items():
        print(f'{name}: answer kept for {sum(results)}/{len(results)}')
    print(f'as the chat sends it: answer kept for {sent_whole} of the {found} whose section the search finds')
