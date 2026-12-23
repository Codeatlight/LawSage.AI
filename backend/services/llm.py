"""One place that talks to the hosted language model (Groq).

GROQ_API_KEY is read from the environment (or backend/.env). GROQ_MODEL picks the model,
so a retired model is a one-line change on the server. When that model's limit for the day
is used up (Groq's free tier allows 100 requests and 200,000 tokens a day per model), requests go to
GROQ_FALLBACK_MODEL instead, which has its own limit. Failures raise LLMError with a
message that says what went wrong, which the pages show to the user.
"""
import logging
import os
import re
import threading
import time

DEFAULT_MODEL = 'openai/gpt-oss-120b'
DEFAULT_FALLBACK = 'openai/gpt-oss-20b'


_last = threading.local()  # which model answered this thread's last request


def used_model():
    """The model that wrote the most recent reply on this thread (the fallback, if it was used)."""
    return getattr(_last, 'model', model_name())


class LLMError(Exception):
    """The model could not answer. str(error) is safe to show to users."""


def model_name():
    return os.getenv('GROQ_MODEL', DEFAULT_MODEL)


def fallback_model():
    return os.getenv('GROQ_FALLBACK_MODEL', DEFAULT_FALLBACK)


def _client():
    key = os.getenv('GROQ_API_KEY')
    if not key:
        raise LLMError('The AI service is not set up on this server yet (GROQ_API_KEY is missing).')
    from groq import Groq
    return Groq(api_key=key, timeout=60, max_retries=0)


def complete(messages, max_tokens=1024, attempts=3, allow_fallback=True):
    """Send chat messages to the model and return its reply text.

    allow_fallback=False keeps to the main model: chat uses it, because the smaller fallback
    model gets legal details wrong far more often."""
    import groq
    client = _client()
    model = model_name()
    for attempt in range(1, attempts + 1):
        try:
            kwargs = {}
            if 'gpt-oss' in model:
                kwargs['reasoning_effort'] = 'low'  # short private reasoning: faster, fewer tokens
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.2,
                max_completion_tokens=max_tokens, **kwargs)
            text = (response.choices[0].message.content or '').strip()
            if not text:
                raise LLMError('The AI service returned an empty answer. Please try again.')
            _last.model = model
            return text
        except groq.RateLimitError as e:
            wait = _retry_after(e)
            if wait > 60 and allow_fallback and fallback_model() and model != fallback_model():
                logging.warning('%s is over its limit for now; using %s', model, fallback_model())
                model = fallback_model()
                continue
            if attempt < attempts and wait <= 20:
                logging.info('Groq rate limit, retrying in %.0f s', wait)
                time.sleep(wait)
                continue
            if wait > 60:
                raise LLMError('LawSage has answered as many questions as its free AI plan allows for now. '
                               'Please try again later.') from e
            raise LLMError('The AI service is busy (rate limit reached). Please try again in a minute.') from e
        except groq.AuthenticationError as e:
            raise LLMError('The AI service rejected this server\'s API key.') from e
        except groq.NotFoundError as e:
            raise LLMError(f'The AI model "{model_name()}" is not available. Set GROQ_MODEL to a current model.') from e
        except groq.BadRequestError as e:
            msg = str(e).lower()
            if 'decommission' in msg or ('model' in msg and 'not' in msg):
                raise LLMError(f'The AI model "{model_name()}" has been retired. Set GROQ_MODEL to a current model.') from e
            raise LLMError('The AI service could not process this request.') from e
        except (groq.APIConnectionError, groq.APITimeoutError) as e:
            if attempt < attempts:
                time.sleep(2)
                continue
            raise LLMError('Could not reach the AI service. Please try again.') from e
        except groq.APIStatusError as e:
            raise LLMError(f'The AI service failed (status {e.status_code}). Please try again.') from e


def normal_spaces(text):
    """The models put narrow no-break spaces into dates, names and amounts, which look like missing
    spaces on a page ("Rs2,45,000"). Beside a number they get the normal width; elsewhere they
    become ordinary spaces, so that a line can break there."""
    text = re.sub(r'[\u202f\u2009](?=\d)|(?<=\d)[\u202f\u2009]', '\u00a0', text)
    return re.sub('[\u202f\u2009]', ' ', text)


def _retry_after(error):
    try:
        return float(error.response.headers.get('retry-after', 10))
    except (AttributeError, TypeError, ValueError):
        return 10.0
