import io
import os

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
