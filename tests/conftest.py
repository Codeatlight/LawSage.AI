"""Test setup: the Flask app runs against a temporary SQLite database, and the
hosted language model is replaced by stubs so the tests run offline in seconds."""
import os
import sys
import tempfile
import types

import pytest

BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend')
sys.path.insert(0, BACKEND)

_tmp = tempfile.mkdtemp(prefix='lawsage-test-')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_tmp, 'test.db')
os.environ['SECRET_KEY'] = 'test-secret'
os.environ.pop('GROQ_API_KEY', None)

PROMPTS = []
SUMMARY = {'unsupported': [], 'written_for_ai': []}  # tests can set the results of the checks the stub returns

chat_stub = types.ModuleType('services.chat')
def _ask(prompt):
    PROMPTS.append(prompt)
    return {'answer': f'{prompt}\nStub answer about Indian law.',
            'sources': [{'label': 'Stub Act, 2000, section 1: Short title', 'cited': True}], 'unchecked': [],
            'search_helped': True}
chat_stub.ask = _ask
sys.modules['services.chat'] = chat_stub

summary_stub = types.ModuleType('services.summarization.summarizer_service')
summary_stub.summarize = lambda text: {'summary': f'Stub summary of {len(text)} characters.',
                                       'rewritten': False, **SUMMARY}
sys.modules['services.summarization.summarizer_service'] = summary_stub

import app as lawsage  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(BACKEND), 'sample_documents')


@pytest.fixture
def app(tmp_path):
    lawsage.app.config.update(TESTING=True, UPLOAD_FOLDER=str(tmp_path))
    with lawsage.app.app_context():
        lawsage.db.drop_all()
        lawsage.db.create_all()
    PROMPTS.clear()
    SUMMARY.update(unsupported=[], written_for_ai=[])
    yield lawsage.app


@pytest.fixture
def client(app):
    return app.test_client()


def signup(client, username='asha', password='longpassword', email='asha@example.com', confirm=None):
    return client.post('/signup', data={
        'username': username, 'email': email, 'password': password,
        'confirm_password': password if confirm is None else confirm,
    })


def login(client, username='asha', password='longpassword', next_url=None):
    url = '/login' + (f'?next={next_url}' if next_url else '')
    return client.post(url, data={'username': username, 'password': password})


@pytest.fixture
def logged_in(client):
    signup(client)
    login(client)
    return client
