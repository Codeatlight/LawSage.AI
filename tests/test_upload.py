import io
import os

import app as lawsage
from conftest import SAMPLES


def upload(client, path=None, name='doc.pdf', data=None):
    if path:
        with open(path, 'rb') as f:
            data = f.read()
    return client.post('/upload', data={'file': (io.BytesIO(data), name)},
                       content_type='multipart/form-data')


def test_upload_summarizes_and_deletes_the_file(logged_in, app):
    response = upload(logged_in, os.path.join(SAMPLES, '01_mutual_nda.pdf'), name='nda.pdf')
    assert response.status_code == 200
    assert b'Stub summary of' in response.data
    assert os.listdir(app.config['UPLOAD_FOLDER']) == []  # nothing kept on the server


def test_every_page_is_read(logged_in):
    response = upload(logged_in, os.path.join(SAMPLES, '05_high_court_judgment.pdf'))
    assert b'VARADARAJAN' in response.data  # the signature is on the last of 4 pages


def test_pages_that_could_not_be_read_are_named(logged_in, monkeypatch):
    text = 'A page with plenty of readable text on it.'
    monkeypatch.setattr(lawsage, 'extract_pdf_text', lambda path: '\n\f'.join([text, ' ', text, 'Page 4']))
    page = upload(logged_in, data=b'%PDF').get_data(as_text=True)
    assert 'little or no text on pages 2, 4.' in page
    monkeypatch.setattr(lawsage, 'extract_pdf_text', lambda path: '\n\f'.join([text, '']))
    assert 'little or no text on page 2.' in upload(logged_in, data=b'%PDF').get_data(as_text=True)


def test_the_page_says_when_the_backup_model_wrote_the_summary(logged_in, monkeypatch):
    monkeypatch.setattr(lawsage, 'used_model', lambda: 'openai/gpt-oss-20b')
    page = upload(logged_in, os.path.join(SAMPLES, '01_mutual_nda.pdf')).get_data(as_text=True)
    assert 'a smaller one wrote this summary' in page and 'openai/gpt-oss-20b' in page


def test_non_pdf_is_refused(logged_in):
    response = upload(logged_in, name='notes.txt', data=b'hello')
    assert response.status_code == 400
    assert b'Only PDF files' in response.data


def test_missing_file_is_refused(logged_in):
    response = logged_in.post('/upload', data={}, content_type='multipart/form-data')
    assert response.status_code == 400


def test_large_upload_is_refused(logged_in, app):
    app.config['MAX_CONTENT_LENGTH'] = 1024
    try:
        response = upload(logged_in, name='big.pdf', data=b'%PDF' + b'0' * 5000)
        assert response.status_code == 413
        assert b'too large' in response.data
    finally:
        app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024


def test_upload_needs_login(client):
    assert upload(client, name='doc.pdf', data=b'%PDF').status_code == 302
