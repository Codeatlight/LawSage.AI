import html
import json
import re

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


def test_the_checks_are_saved_with_the_answer(logged_in):
    answer = logged_in.post('/chat', data={'prompt': 'What is bail?'}).get_json()
    page = logged_in.get('/chat').get_data(as_text=True)
    saved = json.loads(html.unescape(re.search(r'data-checks="([^"]*)"', page)[1]))
    assert saved == {name: answer[name] for name in ('sources', 'unchecked', 'search_helped')}
    assert saved['sources'][0]['label'].startswith('Stub Act') and saved['search_helped'] is True


def test_a_database_from_an_earlier_version_gets_the_new_column(logged_in, app):
    with app.app_context():
        db = lawsage.db
        with db.engine.begin() as connection:          # the table as v3.0.1 made it, with one answer
            connection.execute(db.text('DROP TABLE chat_history'))
            connection.execute(db.text('CREATE TABLE chat_history (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, '
                                       'query VARCHAR(500) NOT NULL, response TEXT NOT NULL, timestamp DATETIME)'))
            connection.execute(db.text("INSERT INTO chat_history (user_id, query, response) VALUES (1, 'An old question', 'An old answer')"))
        lawsage.add_missing_column()
        lawsage.add_missing_column()                   # the next start changes nothing
    logged_in.post('/chat', data={'prompt': 'A new question'})
    page = logged_in.get('/chat').get_data(as_text=True)
    assert 'data-response="An old answer" data-checks=""' in page and 'A new question' in page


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
    assert lawsage.clean_response('Q', '*General information.*' + ' 2 * 3 * 4') == 'General information. 2 * 3 * 4'
    assert lawsage.clean_response('Q', 'Pay Asha\u202fNaik Rs\u202f500.') == 'Pay Asha Naik Rs\u00a0500.'
