from conftest import login, signup


def test_signup_then_login(client):
    assert signup(client).status_code == 302
    response = login(client)
    assert response.status_code == 302
    assert response.headers['Location'] == '/'


def test_duplicate_username_is_refused_without_crashing(client):
    signup(client)
    response = signup(client, email='other@example.com')
    assert response.status_code == 400
    assert b'That username is taken' in response.data


def test_duplicate_email_is_refused(client):
    signup(client)
    response = signup(client, username='someone')
    assert response.status_code == 400
    assert b'already exists' in response.data


def test_short_password_is_refused(client):
    response = signup(client, password='short')
    assert response.status_code == 400
    assert b'at least 8 characters' in response.data


def test_passwords_must_match(client):
    response = signup(client, confirm='different-password')
    assert response.status_code == 400
    assert b"don&#39;t match" in response.data


def test_wrong_password_shows_a_message(client):
    signup(client)
    response = login(client, password='wrong-password')
    assert response.status_code == 401
    assert b'Login failed' in response.data


def test_login_follows_next_only_within_the_site(client):
    signup(client)
    assert login(client, next_url='/chat').headers['Location'] == '/chat'
    for outside in ['https://evil.example', '//evil.example', '/\\evil.example']:
        client.get('/logout')
        assert login(client, next_url=outside).headers['Location'] == '/'


def test_logout_logs_out(logged_in):
    assert logged_in.get('/chat').status_code == 200
    logged_in.get('/logout')
    assert logged_in.get('/chat').status_code == 302


def test_session_cookie_is_not_sent_cross_site(client):
    signup(client)
    response = login(client)
    assert 'SameSite=Lax' in response.headers.get('Set-Cookie', '')
