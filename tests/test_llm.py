"""The hosted model's failures reach the user as clear messages, and the summary flow
rewrites a summary once when the fact check finds unsupported facts."""
import importlib.util
import io
import os

import pytest

import app as lawsage
from conftest import BACKEND, SAMPLES, SUMMARY
from services import llm


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    with pytest.raises(llm.LLMError, match='GROQ_API_KEY'):
        llm.complete([{'role': 'user', 'content': 'hi'}])


def test_model_is_a_setting(monkeypatch):
    monkeypatch.delenv('GROQ_MODEL', raising=False)
    assert llm.model_name() == llm.DEFAULT_MODEL
    monkeypatch.setenv('GROQ_MODEL', 'openai/gpt-oss-20b')
    assert llm.model_name() == 'openai/gpt-oss-20b'


def test_chat_shows_the_reason_when_the_model_fails(logged_in, monkeypatch):
    def broken(_prompt):
        raise llm.LLMError('The AI service is busy (rate limit reached). Please try again in a minute.')
    monkeypatch.setattr(lawsage, 'ask', broken)
    response = logged_in.post('/chat', data={'prompt': 'What is bail?'})
    assert response.status_code == 503
    assert 'rate limit' in response.get_json()['error']
    assert 'What is bail?' not in logged_in.get('/chat').get_data(as_text=True)  # failed answers aren't saved


def test_summary_page_lists_unsupported_facts(logged_in):
    SUMMARY['unsupported'] = [{'kind': 'currency', 'text': 'dollars'}]
    with open(os.path.join(SAMPLES, '04_legal_notice_cheque_dishonour.pdf'), 'rb') as f:
        response = logged_in.post('/upload', data={'file': (io.BytesIO(f.read()), 'notice.pdf')},
                                  content_type='multipart/form-data')
    page = response.get_data(as_text=True)
    assert 'could not be found in the document' in page and 'dollars' in page


def test_summary_page_says_when_the_check_passed(logged_in):
    with open(os.path.join(SAMPLES, '04_legal_notice_cheque_dishonour.pdf'), 'rb') as f:
        response = logged_in.post('/upload', data={'file': (io.BytesIO(f.read()), 'notice.pdf')},
                                  content_type='multipart/form-data')
    page = response.get_data(as_text=True)
    assert 'Checked: the amounts' in page and 'cannot tell whether they are put together correctly' in page
    assert 'written for AI tools' not in page and 'little or no text' not in page and 'a smaller one wrote' not in page


def _real_summarizer():
    """Load the real summarizer module (conftest replaces it with a stub for the app)."""
    path = os.path.join(BACKEND, 'services', 'summarization', 'summarizer_service.py')
    spec = importlib.util.spec_from_file_location('real_summarizer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unsupported_summary_is_rewritten_once(monkeypatch):
    summarizer = _real_summarizer()
    replies = iter(['The trader owes two million dollars.', 'The trader owes Rs 2,45,000.'])
    prompts = []
    monkeypatch.setattr(summarizer, 'complete', lambda messages, max_tokens: (prompts.append(messages[-1]['content']), next(replies))[1])
    result = summarizer.summarize('Cheque for Rs 2,45,000 was dishonoured.')
    assert result == {'summary': 'The trader owes Rs 2,45,000.', 'unsupported': [], 'rewritten': True, 'written_for_ai': []}
    assert 'dollars' in prompts[1]  # the rewrite request names what was wrong


def test_long_documents_are_summarized_in_parts(monkeypatch):
    summarizer = _real_summarizer()
    monkeypatch.setattr(summarizer, 'CHUNK_CHARS', 100)
    calls = []
    monkeypatch.setattr(summarizer, 'complete', lambda messages, max_tokens: (calls.append(1), 'A short summary.')[1])
    result = summarizer.summarize('\n'.join(['A paragraph of the agreement text.'] * 6))
    assert len(calls) == 4  # three parts, then one call to combine them
    assert result['summary'] == 'A short summary.'


class _FakeResponse:
    def __init__(self, text):
        self.choices = [type('C', (), {'message': type('M', (), {'content': text})()})()]


def test_daily_limit_switches_to_the_fallback_model(monkeypatch):
    import groq
    import httpx
    asked = []

    class FakeCompletions:
        def create(self, model, **kwargs):
            asked.append(model)
            if model == 'openai/gpt-oss-120b':
                request = httpx.Request('POST', 'https://api.groq.com')
                response = httpx.Response(429, headers={'retry-after': '864'}, request=request)
                raise groq.RateLimitError('requests per day', response=response, body=None)
            return _FakeResponse('Answer from the fallback.')

    fake = type('Client', (), {'chat': type('Chat', (), {'completions': FakeCompletions()})()})()
    monkeypatch.setattr(llm, '_client', lambda: fake)
    monkeypatch.delenv('GROQ_MODEL', raising=False)
    monkeypatch.delenv('GROQ_FALLBACK_MODEL', raising=False)
    assert llm.complete([{'role': 'user', 'content': 'hi'}]) == 'Answer from the fallback.'
    assert asked == ['openai/gpt-oss-120b', 'openai/gpt-oss-20b']


def test_chat_does_not_use_the_fallback(monkeypatch):
    import groq
    import httpx
    asked = []

    class FakeCompletions:
        def create(self, model, **kwargs):
            asked.append(model)
            request = httpx.Request('POST', 'https://api.groq.com')
            raise groq.RateLimitError('requests per day', body=None,
                                      response=httpx.Response(429, headers={'retry-after': '864'}, request=request))

    fake = type('Client', (), {'chat': type('Chat', (), {'completions': FakeCompletions()})()})()
    monkeypatch.setattr(llm, '_client', lambda: fake)
    with pytest.raises(llm.LLMError, match='free AI plan'):
        llm.complete([{'role': 'user', 'content': 'hi'}], allow_fallback=False)
    assert asked == [llm.model_name()]
