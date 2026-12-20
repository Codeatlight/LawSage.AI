import app as lawsage
from conftest import PROMPTS


def test_chat_needs_login(client):
    response = client.get('/chat')
    assert response.status_code == 302
    assert '/login' in response.headers['Location']


def test_chat_answers_and_saves_history(logged_in):
    response = logged_in.post('/chat', data={'prompt': 'What is bail?'})
    assert response.status_code == 200
    # the repeated prompt line is removed from the answer
    assert response.get_json()['response'] == 'Stub answer about Indian law.'
    assert response.get_json()['sources'] == [{'label': 'Stub Act, 2000, section 1: Short title', 'cited': True}]
    assert response.get_json()['unchecked'] == []
    page = logged_in.get('/chat').get_data(as_text=True)
    assert 'What is bail?' in page and 'data-response="Stub answer about Indian law."' in page


def test_history_only_shows_your_own_questions(client):
    from conftest import login, signup
    signup(client)
    login(client)
    client.post('/chat', data={'prompt': 'Private question'})
    client.get('/logout')
    signup(client, username='ravi', email='ravi@example.com')
    login(client, username='ravi')
    assert 'Private question' not in client.get('/chat').get_data(as_text=True)


def test_empty_and_long_prompts_are_refused(logged_in):
    assert logged_in.post('/chat', data={'prompt': '   '}).status_code == 400
    long_prompt = 'x' * (lawsage.MAX_PROMPT_CHARS + 1)
    response = logged_in.post('/chat', data={'prompt': long_prompt})
    assert response.status_code == 400
    assert 'under 500 characters' in response.get_json()['error']
    assert PROMPTS == []  # the model was never called


def test_api_chat(logged_in):
    response = logged_in.post('/api/chat', json={'message': 'What is a FIR?'})
    assert response.status_code == 200
    assert 'Stub answer' in response.get_json()['response']
    assert logged_in.post('/api/chat', data='not json').status_code == 400


def test_clean_response_drops_a_repeated_prompt():
    assert lawsage.clean_response('Hi', 'hi\nAnswer') == 'Answer'
    assert lawsage.clean_response('Hi', 'Answer') == 'Answer'


def test_clean_response_drops_markdown():
    assert lawsage.clean_response('Q', '## Rule\nPay within **15 days**.') == 'Rule\nPay within 15 days.'
