"""Measure answer accuracy and speed, and count unsupported facts in summaries.

Run from the repository root with the backend's Python:
    python eval/run_eval.py chat --label tinyllama
    python eval/run_eval.py summaries --label legal-pegasus

Chat answers are scored against eval/legal_questions.json: an answer passes when it
states the key fact (for example "30 days"). Summaries of the PDFs in
sample_documents/ are checked with services/fact_check.py. Results are written to
eval/results/<label>_<kind>.json.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'backend'))
RESULTS = os.path.join(ROOT, 'eval', 'results')

try:   # GROQ_API_KEY can live in backend/.env, as for the app
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, 'backend', '.env'))
except ImportError:
    pass


def normalize(text):
    # models often write '2\u202fyears' or 'twenty\u2011four': use plain spaces and hyphens
    for ch in '\u00a0\u202f\u2009\u2007':
        text = text.replace(ch, ' ')
    for ch in '\u2010\u2011\u2012\u2013':
        text = text.replace(ch, '-')
    return text.replace('*', '').lower()


def passes(answer, item):
    text = normalize(answer)
    if 'any_of' in item and not any(k in text for k in item['any_of']):
        return False
    for group in item.get('all_of', []):
        if not any(k in text for k in group):
            return False
    # a known wrong figure fails the answer even when the right one is also mentioned
    return not any(k in text for k in item.get('none_of', []))


def run_chat(label, repeat=1, gap=0, questions='legal_questions.json'):
    from services.chat import ask
    with open(os.path.join(ROOT, 'eval', questions), encoding='utf-8') as f:
        items = json.load(f)
    rows = []
    for item in [i for _ in range(repeat) for i in items]:
        start = time.perf_counter()
        result = ask(item['question'])
        secs = time.perf_counter() - start
        answer = result['answer']
        ok = passes(answer, item)
        # 'sections' in a question lists labels (or the start of labels) of the law that answers it.
        found = None if 'sections' not in item else any(
            src['label'].lower().startswith(want.lower()) for want in item['sections'] for src in result['sources'])
        rows.append({'id': item['id'], 'pass': ok, 'seconds': round(secs, 1), 'expected': item['answer'],
                     'answer': answer, 'sources': result['sources'], 'unchecked': result['unchecked'],
                     'found_section': found})
        print(f"{'PASS' if ok else 'FAIL'}  {secs:6.1f}s  {item['id']}"
              + ('' if found is None else '  section found' if found else '  SECTION MISSED')
              + (f"  unchecked: {', '.join(result['unchecked'])}" if result['unchecked'] else ''), flush=True)
        if gap:
            time.sleep(gap)   # stay under the free tier's tokens-per-minute limit
    score = sum(r['pass'] for r in rows)
    times = sorted(r['seconds'] for r in rows)
    per_run = [sum(r['pass'] for r in rows[i:i + len(items)]) for i in range(0, len(rows), len(items))]
    checked = [r for r in rows if r['found_section'] is not None]
    summary = {'label': label, 'questions': questions, 'passed': score, 'total': len(rows), 'runs': repeat,
               'passed_per_run': per_run, 'median_seconds': times[len(times) // 2],
               'section_found': sum(r['found_section'] for r in checked), 'section_checked': len(checked), 'rows': rows}
    print(f"\n{label}: {score}/{len(rows)} correct over {repeat} run(s) {per_run}, median {summary['median_seconds']} s per answer"
          + (f", right section found {summary['section_found']}/{len(checked)}" if checked else ''))
    return summary


def regrade(label):
    with open(os.path.join(RESULTS, f'{label}_chat.json'), encoding='utf-8') as f:
        result = json.load(f)
    with open(os.path.join(ROOT, 'eval', result.get('questions', 'legal_questions.json')), encoding='utf-8') as f:
        items = {i['id']: i for i in json.load(f)}
    for row in result['rows']:
        row['pass'] = passes(row['answer'], items[row['id']])
        print(f"{'PASS' if row['pass'] else 'FAIL'}  {row['id']}")
    result['passed'] = sum(r['pass'] for r in result['rows'])
    print(f"\n{label}: {result['passed']}/{result['total']} correct")
    return result


def run_summaries(label):
    from services.document_processing.pdf_extractor import extract_pdf_text
    from services.fact_check import unsupported_facts
    from services.summarization.summarizer_service import summarize_text
    folder = os.path.join(ROOT, 'sample_documents')
    rows = []
    for name in sorted(n for n in os.listdir(folder) if n.endswith('.pdf')):
        text = extract_pdf_text(os.path.join(folder, name))
        start = time.perf_counter()
        summary = summarize_text(text)
        secs = time.perf_counter() - start
        issues = unsupported_facts(summary, text)
        rows.append({'document': name, 'seconds': round(secs, 1), 'issues': issues, 'summary': summary})
        print(f"{len(issues)} unsupported  {secs:6.1f}s  {name}  {[i['text'] for i in issues]}", flush=True)
    bad = sum(1 for r in rows if r['issues'])
    summary = {'label': label, 'documents': len(rows), 'with_unsupported_facts': bad,
               'unsupported_facts': sum(len(r['issues']) for r in rows), 'rows': rows}
    print(f"\n{label}: {bad}/{len(rows)} summaries contain facts the document does not support "
          f"({summary['unsupported_facts']} in total)")
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['chat', 'summaries', 'regrade'])
    parser.add_argument('--label', required=True)
    parser.add_argument('--repeat', type=int, default=1, help='ask every question this many times')
    parser.add_argument('--gap', type=float, default=0, help='seconds to wait between chat questions')
    parser.add_argument('--questions', default='legal_questions.json', help='question file in eval/')
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    if args.kind == 'regrade':  # score saved chat answers again with the current rules
        result, kind = regrade(args.label), 'chat'
    else:
        result, kind = (run_chat(args.label, args.repeat, args.gap, args.questions), 'chat') if args.kind == 'chat' else (run_summaries(args.label), 'summaries')
    with open(os.path.join(RESULTS, f'{args.label}_{kind}.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
