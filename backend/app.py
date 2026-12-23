from datetime import datetime
from urllib.parse import urlsplit
import json
import logging
import os
import re
import uuid

from flask import Flask, redirect, render_template, request, jsonify, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from sqlalchemy.exc import IntegrityError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Settings such as GROQ_API_KEY can live in backend/.env (never committed).
load_dotenv(os.path.join(BASE_DIR, '.env'))

from services.document_processing.pdf_extractor import extract_pdf_text  # noqa: E402
from services.llm import LLMError, model_name, normal_spaces, used_model  # noqa: E402
from services.summarization.summarizer_service import summarize  # noqa: E402
from services.chat import ask  # noqa: E402
import pymysql  # noqa: E402
pymysql.install_as_MySQLdb()

INSTANCE_DIR = os.path.join(os.path.dirname(BASE_DIR), 'instance')

MAX_PROMPT_CHARS = 500        # matches the ChatHistory.query column
MAX_RESPONSE_CHARS = 50000
HISTORY_IN_SIDEBAR = 20
READABLE_PAGE = 25            # letters and digits; a page with fewer is reported as not read
# What the page shows under an answer besides its text; saved with it (see services/chat.py).
CHECKS = ('sources', 'unchecked', 'search_helped')

app = Flask(__name__, template_folder='../frontend/templates', static_folder='../frontend/static')
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['ALLOWED_EXTENSIONS'] = {'pdf'}
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_UPLOAD_MB', '10')) * 1024 * 1024

# Database: set DATABASE_URL for MySQL (e.g. mysql+pymysql://user:password@127.0.0.1:3306/lawsage).
# Without it, a local SQLite file in instance/ is used so the app runs with no database setup.
os.makedirs(INSTANCE_DIR, exist_ok=True)
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv(
    'DATABASE_URL', 'sqlite:///' + os.path.join(INSTANCE_DIR, 'lawsage.db')
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Session signing key: set SECRET_KEY in production. The random fallback logs everyone out on restart.
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or os.urandom(24).hex()
if not os.getenv('SECRET_KEY'):
    logging.warning('SECRET_KEY is not set; using a random key for this run.')

# Browsers don't send these cookies with requests started by other sites, which blocks
# cross-site form posts (CSRF) made with a visitor's login.
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['REMEMBER_COOKIE_SAMESITE'] = 'Lax'


def answer(prompt):
    """Ask the chat model and tidy the reply. Returns {'response', 'sources', 'unchecked', 'search_helped'}.
    Raises LLMError when the model can't answer."""
    result = ask(prompt)
    response = clean_response(prompt, result['answer'])
    if len(response) > MAX_RESPONSE_CHARS:
        response = response[:MAX_RESPONSE_CHARS] + "... [Response truncated]"
    return {'response': response, **{name: result[name] for name in CHECKS}}


def clean_response(prompt, response):
    # The page shows plain text, so drop Markdown emphasis and heading marks if the model adds them.
    response = re.sub(r'\*\*(.+?)\*\*', r'\1', normal_spaces(response))
    response = re.sub(r'(?<![\w*])\*(?=\S)([^*\n]+)(?<=\S)\*(?![\w*])', r'\1', response)
    response = re.sub(r'(?m)^#{1,6}\s+', '', response)
    lines = response.splitlines()
    if lines and lines[0].strip().lower() == prompt.strip().lower():
        lines = lines[1:]
    return '\n'.join(lines)


def safe_next(target):
    """Only follow `next` to a page on this site, never to another host."""
    if target and target.startswith('/') and not target.startswith(('//', '/\\')):
        parts = urlsplit(target)
        if not parts.scheme and not parts.netloc:
            return target
    return url_for('home')


db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=True)
    chats = db.relationship('ChatHistory', backref='owner', lazy=True)

    def __repr__(self):
        return f'<User {self.username}>'


class ChatHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    query = db.Column(db.String(500), nullable=False)
    response = db.Column(db.Text, nullable=False)  # Changed to TEXT for unlimited length
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    checks = db.Column(db.Text)  # CHECKS of the answer as JSON; empty for answers saved before v3.0.2

    def __repr__(self):
        return f'<ChatHistory {self.id}>'


def add_missing_column():
    """create_all() makes missing tables but leaves existing ones as they are, so a database made
    by an earlier version needs the column that v3.0.2 added."""
    table = ChatHistory.__tablename__
    if 'checks' not in {column['name'] for column in db.inspect(db.engine).get_columns(table)}:
        with db.engine.begin() as connection:
            connection.execute(db.text(f'ALTER TABLE {table} ADD COLUMN checks TEXT'))
        logging.info('Added the column "checks" to %s', table)


with app.app_context():
    db.create_all()
    add_missing_column()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def save_chat(prompt, result):
    checks = json.dumps({name: result[name] for name in CHECKS}, ensure_ascii=False)
    db.session.add(ChatHistory(query=prompt, response=result['response'], checks=checks, user_id=current_user.id))
    db.session.commit()


def check_prompt(prompt):
    """Return an error message for an unusable prompt, or None."""
    if not prompt:
        return 'Please type a question.'
    if len(prompt) > MAX_PROMPT_CHARS:
        return f'Please keep questions under {MAX_PROMPT_CHARS} characters.'
    return None


@app.route('/')
def home():
    return render_template('index.html', model=model_name().split('/')[-1])


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(safe_next(request.args.get('next')))
        flash('Login failed. Check your username and password and try again.', 'danger')
        return render_template('login.html'), 401
    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower() or None
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', password)

        error = None
        if not 3 <= len(username) <= 80:
            error = 'Usernames must be 3 to 80 characters long.'
        elif email and ('@' not in email or len(email) > 120):
            error = 'Please enter a valid email address.'
        elif len(password) < 8:
            error = 'Passwords must be at least 8 characters long.'
        elif password != confirm:
            error = "The two passwords don't match."
        elif User.query.filter_by(username=username).first():
            error = 'That username is taken. Please choose another.'
        elif email and User.query.filter_by(email=email).first():
            error = 'An account with that email already exists. Try logging in.'

        if error is None:
            db.session.add(User(username=username, password=generate_password_hash(password), email=email))
            try:
                db.session.commit()
            except IntegrityError:  # someone took the name or email a moment ago
                db.session.rollback()
                error = 'That username or email is already registered.'

        if error:
            flash(error, 'danger')
            return render_template('signup.html'), 400
        flash('Signup successful! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


@app.route('/chat', methods=['GET', 'POST'])
@login_required
def chat():
    if request.method == 'POST':
        user_input = (request.form.get('prompt') or '').strip()
        error = check_prompt(user_input)
        if error:
            return jsonify({'error': error}), 400
        try:
            result = answer(user_input)
        except LLMError as e:
            return jsonify({'error': str(e)}), 503
        save_chat(user_input, result)
        return jsonify({**result, 'model': used_model().split('/')[-1]})

    # ChatHistory has a column named `query`, which hides the usual ChatHistory.query helper.
    previous_chats = db.session.scalars(
        db.select(ChatHistory).filter_by(user_id=current_user.id)
        .order_by(ChatHistory.timestamp.desc(), ChatHistory.id.desc())
        .limit(HISTORY_IN_SIDEBAR)
    ).all()
    return render_template('chat.html', previous_chats=previous_chats, model=model_name().split('/')[-1])


@app.route('/summary')
@login_required
def summary():
    return render_template('summary.html')


@app.route('/upload', methods=['POST'])
@login_required
def upload():
    file = request.files.get('file')
    if file is None or file.filename == '':
        return render_template('summary.html', error='Please choose a PDF file to upload.'), 400
    if not allowed_file(file.filename):
        return render_template('summary.html', error='Only PDF files can be summarized.'), 400

    # Each upload gets its own name so two users' files never overwrite each other,
    # and the file is deleted once its text is read: legal documents aren't kept on the server.
    filename = secure_filename(file.filename) or 'document.pdf'
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{uuid.uuid4().hex}_{filename}')
    file.save(filepath)
    try:
        extracted_text = extract_pdf_text(filepath)
    finally:
        try:
            os.remove(filepath)
        except OSError:
            logging.warning('Could not delete uploaded file %s', filepath)

    if not extracted_text or not extracted_text.strip():
        return render_template('summary.html', error='No text could be read from that PDF.'), 400

    try:
        result = summarize(extracted_text)
    except LLMError as e:
        return render_template('summary.html', error=str(e)), 503
    unread = [number for number, page in enumerate(extracted_text.split('\f'), 1)
              if len(re.findall(r'[^\W_]', page)) < READABLE_PAGE]
    return render_template('summary.html', extracted_text=extracted_text, summary_text=result['summary'],
                           unsupported=result['unsupported'], written_for_ai=result['written_for_ai'],
                           unread_pages=unread, model=used_model(), backup_model=used_model() != model_name())


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):
    limit_mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
    return render_template('summary.html', error=f'That file is too large. The limit is {limit_mb} MB.'), 413


@app.route('/api/chat', methods=['POST'])
@login_required
def chat_api():
    data = request.get_json(silent=True) or {}
    user_input = str(data.get('message') or '').strip()
    error = check_prompt(user_input)
    if error:
        return jsonify({'error': error}), 400
    try:
        result = answer(user_input)
    except LLMError as e:
        return jsonify({'error': str(e)}), 503
    save_chat(user_input, result)
    return jsonify(result)


@app.route('/api/chat/model-info', methods=['GET'])
@login_required
def get_chat_model_info():
    """Which model answers questions and writes summaries."""
    return jsonify({'model_name': model_name(), 'provider': 'Groq'})


os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

if __name__ == '__main__':
    port = int(os.getenv('PORT', '5000'))
    if os.getenv('FLASK_DEBUG') == '1':
        # Development only: the debugger can run code, so it only listens on this computer.
        app.run(debug=True, threaded=True, use_reloader=False, host='127.0.0.1', port=port)
    else:
        from waitress import serve
        from services import statutes
        host = os.getenv('HOST', '0.0.0.0')
        logging.basicConfig(level=logging.INFO)
        statutes.library()   # load the law index now, so the first question isn't slower
        logging.info('LawSage.AI serving on http://%s:%s', host, port)
        serve(app, host=host, port=port, threads=4)
