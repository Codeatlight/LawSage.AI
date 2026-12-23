"""Law search, the grounded prompt and the citation check, with a small made-up library."""
import gzip
import hashlib
import importlib.util
import io
import json
import os
import ssl
import urllib.error

import numpy as np
import pytest

from conftest import BACKEND
from services import statutes
from services.statutes import build, changes, gazette
from services.statutes import sources as acts
from services.statutes.citations import cited, sources, unchecked
from services.statutes.glossary import expand

NI = 'The Negotiable Instruments Act, 1881'
SECTIONS = [
    {'key': f'{NI}|s.138', 'label': f'{NI}, section 138: Dishonour of cheque for insufficiency of funds',
     'text': 'Where any cheque is returned by the bank unpaid ... the payee makes a demand by giving a notice '
             'in writing within thirty days ... punished with imprisonment up to two years.'},
    {'key': f'{NI}|s.142', 'label': f'{NI}, section 142: Cognizance of offences',
     'text': 'No court shall take cognizance of any offence punishable under section 138 except upon a complaint '
             'made within one month of the date on which the cause of action arises.'},
    {'key': 'The Constitution of India|Art.22', 'label': 'The Constitution of India, article 22: Protection against arrest',
     'text': 'Every person who is arrested shall be produced before the nearest magistrate within twenty-four hours.'},
    {'key': 'The Majority Act, 1875|s.3', 'label': 'The Majority Act, 1875, section 3: Age of majority',
     'text': 'Every person domiciled in India shall attain the age of majority on completing eighteen years.'},
]


def real_chat():
    """The real services/chat.py (conftest replaces it with a stub for the app tests)."""
    spec = importlib.util.spec_from_file_location('real_chat', os.path.join(BACKEND, 'services', 'chat.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_keyword_search_finds_the_section():
    lib = statutes.Library(SECTIONS)
    assert lib.find('cheque bounced, when to send notice?')[0]['key'] == f'{NI}|s.138'
    assert lib.find('age of majority')[0]['key'] == 'The Majority Act, 1875|s.3'
    assert len(lib.find('cheque', k=1)) == 1


def test_meaning_search_is_merged_with_keywords():
    # A fake embedding: question and section 22 point the same way, the rest are unrelated.
    vectors = np.eye(4, dtype=np.float32)
    lib = statutes.Library(SECTIONS, vectors, embed_query=lambda q: [0, 0, 1, 0])
    assert lib.find('police held me overnight')[0]['key'] == 'The Constitution of India|Art.22'


def test_nothing_is_returned_when_no_section_is_close():
    vectors = np.eye(4, dtype=np.float32)
    lib = statutes.Library(SECTIONS, vectors, embed_query=lambda q: [0.3, 0.3, 0.3, 0.3])
    assert lib.find('what is the capital of France?') == []


def test_everyday_words_get_the_legal_terms():
    asked = 'Is a WhatsApp chat printout accepted as evidence in court?'
    search = expand(asked)
    assert search.startswith(asked)
    assert 'electronic record' in search and 'admissibility' in search
    assert 'lease' in expand('How much notice must my landlord give?')
    assert 'deducted at source' in expand('What is the TDS on rent?') and 'surety' in expand('I was the guarantor of a loan')
    assert 'capital gains' in expand('What tax do I pay when I sell my flat?')
    for asked in ('What is GDP?', 'Who pays the property tax when a house is sold?'):
        assert expand(asked) == asked


def test_a_section_named_in_the_question_ranks_first():
    bns = 'The Bharatiya Nyaya Sanhita, 2023'
    theft = {'key': f'{bns}|s.303', 'label': f'{bns}, section 303: Theft',
             'text': 'Whoever intending to take dishonestly any movable property out of the possession of any '
                     'person without consent moves that property ' * 5 + 'commits theft.'}
    clerk = {'key': f'{bns}|s.306', 'label': f'{bns}, section 306: Theft by clerk or servant',
             'text': 'Whoever being a clerk commits theft shall be punished for theft.'}
    lib = statutes.Library([clerk, theft])
    assert lib.keyword_ranking('jail term for theft')[0] == 0      # keywords alone prefer the clerk
    assert lib.find('What is the jail term for theft?')[0]['key'] == f'{bns}|s.303'


def test_closeness_is_judged_on_the_users_own_words():
    # The added term "theft" would match a section, but the question itself is not about law.
    vectors = np.eye(4, dtype=np.float32)
    lib = statutes.Library(SECTIONS, vectors,
                           embed_query=lambda q: [0, 0, 1, 0] if 'theft' in q else [0.3, 0.3, 0.3, 0.3])
    assert lib.find('My dog stole my sandwich') == []


def test_an_unbuilt_library_finds_nothing(tmp_path):
    lib = statutes.load(str(tmp_path))
    assert lib.sections == [] and lib.find('cheque') == []


def test_cited_numbers():
    text = 'Under Section 138(b) of the NI Act and sections 142 and 143A, read with Article 21 and Art. 22(1).'
    assert cited(text) == {'section': {'138', '142', '143A'}, 'article': {'21', '22'}}
    assert cited('Pay within 15 days of the notice.') == {'section': set(), 'article': set()}


def test_citations_from_the_supplied_text_pass():
    given = [SECTIONS[1]]                       # section 142, whose text names section 138
    assert unchecked('File under section 142; the offence is under section 138.', given) == []
    assert unchecked('See section 420 and Article 21.', given) == ['section 420', 'article 21']


def test_articles_and_sections_are_kept_apart():
    assert unchecked('Article 22 protects you.', [SECTIONS[2]]) == []
    assert unchecked('Section 22 protects you.', [SECTIONS[2]]) == ['section 22']


def test_prompt_includes_the_found_law():
    chat = real_chat()
    prompt = chat.prompt_for(SECTIONS[:1])
    assert 'cite only provisions that appear below' in prompt and 'section 138: Dishonour' in prompt
    assert 'No passages of Indian law matched' in chat.prompt_for([])
    assert chat.prompt_for([], have_library=False).startswith(chat.SYSTEM_PROMPT)


def test_ask_returns_sources_and_flags_unsupported_citations(monkeypatch):
    chat = real_chat()
    seen = {}
    monkeypatch.setattr(chat.statutes, 'find', lambda q, k, terms: seen.update(k=k, terms=terms) or SECTIONS[:2])
    monkeypatch.setattr(chat.statutes, 'available', lambda: True)
    monkeypatch.setattr(chat, 'legal_terms', lambda q: 'dishonour of cheque')
    def fake_complete(messages, **kwargs):
        seen.update(kwargs, system=messages[0]['content'])
        return 'Send notice within 30 days (section 138). Also see section 420.'
    monkeypatch.setattr(chat, 'complete', fake_complete)
    result = chat.ask('Cheque bounced?')
    assert result['sources'] == [{'label': SECTIONS[0]['label'], 'cited': True}, {'label': SECTIONS[1]['label'], 'cited': False}]
    assert result['unchecked'] == ['section 420']
    assert seen['allow_fallback'] is False and 'Cognizance of offences' in seen['system']
    assert seen['terms'] == 'dishonour of cheque' and seen['k'] == chat.SECTIONS == 12
    assert result['search_helped'] is True


class FakeGroq:
    """Stands in for the Groq client: replies with `reply`, or raises `error` (for every model, or
    only for those in `failing`)."""
    def __init__(self, reply='', error=None, failing=None):
        self.reply, self.error, self.failing, self.asked = reply, error, failing, []
        self.chat = self.completions = self

    def with_options(self, **kwargs):
        return self

    def create(self, model, **kwargs):
        self.asked.append(model)
        if self.error and (self.failing is None or model in self.failing):
            raise self.error
        message = type('M', (), {'content': self.reply})
        return type('R', (), {'choices': [type('C', (), {'message': message})]})


def test_search_terms_come_from_the_small_model(monkeypatch):
    from services import llm
    from services.statutes import terms
    fake = FakeGroq(reply='  kidnapping for ransom,\n Bharatiya Nyaya Sanhita ')
    monkeypatch.setattr(llm, '_client', lambda: fake)
    assert terms.legal_terms('They took a child and want money') == 'kidnapping for ransom, Bharatiya Nyaya Sanhita'
    fake.reply = 'NONE'
    assert terms.legal_terms('Tell me a joke') == ''


def test_search_goes_ahead_without_terms_when_the_small_models_fail(monkeypatch):
    from services import llm
    from services.statutes import terms
    fake = FakeGroq(error=TimeoutError())
    monkeypatch.setattr(llm, '_client', lambda: fake)
    assert terms.legal_terms('Cheque bounced?') is None                 # None: no help, '' : not about law
    assert fake.asked == [terms.DEFAULT_SEARCH_MODEL, llm.DEFAULT_FALLBACK]
    fake = FakeGroq(reply='dishonour of cheque')
    monkeypatch.setattr(llm, '_client', lambda: fake)
    monkeypatch.setenv('GROQ_SEARCH_MODEL', '')      # turned off: no request at all
    assert terms.legal_terms('Cheque bounced?') is None and fake.asked == []


def test_the_backup_model_gives_the_terms_when_the_first_is_over_its_limit(monkeypatch):
    from services import llm
    from services.statutes import terms
    first, second = terms.DEFAULT_SEARCH_MODEL, llm.DEFAULT_FALLBACK
    limit = type('RateLimitError', (Exception,), {'response': type('R', (), {'headers': {'retry-after': '600'}})})()
    fake, now = FakeGroq(reply='dishonour of cheque', error=limit, failing=[first]), [1000.0]
    monkeypatch.setattr(llm, '_client', lambda: fake)
    monkeypatch.setattr(terms, '_resting', {})
    monkeypatch.setattr(terms.time, 'monotonic', lambda: now[0])
    assert terms.legal_terms('Cheque bounced?') == 'dishonour of cheque' and fake.asked == [first, second]
    assert terms.legal_terms('Cheque bounced?') == 'dishonour of cheque' and fake.asked[2:] == [second]   # not asked again yet
    now[0] += 601
    terms.legal_terms('Cheque bounced?')
    assert fake.asked[3:] == [first, second]


def test_an_answer_says_when_the_search_had_no_help(monkeypatch):
    chat = real_chat()
    monkeypatch.setattr(chat.statutes, 'find', lambda q, k, terms: SECTIONS[:2])
    monkeypatch.setattr(chat.statutes, 'available', lambda: True)
    monkeypatch.setattr(chat, 'legal_terms', lambda q: None)
    monkeypatch.setattr(chat, 'complete', lambda messages, **kwargs: 'Send notice within 30 days (section 138).')
    assert chat.ask('Cheque bounced?')['search_helped'] is False


def test_terms_from_the_search_model_let_short_questions_through():
    vectors = np.eye(4, dtype=np.float32)
    lib = statutes.Library(SECTIONS, vectors, embed_query=lambda q: [0.3, 0.3, 0.3, 0.3])
    assert lib.find('my cheque came back') == []
    assert lib.find('my cheque came back', terms='dishonour of cheque')[0]['key'] == f'{NI}|s.138'


def test_pdf_sections_are_split_and_cleaned():
    text = ('\nCONTENTS\n57. Arrest without warrant.— \n58. Person arrested not to be detained more than twenty-four hours.—\n'
            'BODY\n57. Arrest without warrant.— A police officer may arrest.\nI\nn\n'
            '58. Person arrested not to be detained more than twenty-four hours.— No police officer shall detain.\nd\n')
    docs = build.split_sections(text, 'BNSS', build.PDF_HEADING, 's.')
    assert [d['key'] for d in docs] == ['BNSS|s.57', 'BNSS|s.58']
    assert docs[0]['text'] == '57. Arrest without warrant.— A police officer may arrest.'   # watermark letters dropped
    assert 'No police officer shall detain.' in docs[1]['text']


def test_page_numbers_and_running_heads_are_dropped():
    drop = build.drop_page_number
    assert drop('the closure compensation shall be fifteen days\n45') == 'the closure compensation shall be fifteen days'
    head = '(Part VI.\u2014The States)\n'
    assert drop('104 THE CONSTITUTION OF INDIA\n' + head + '226. Power of High Courts') == '226. Power of High Courts'
    assert drop('THE CONSTITUTION OF INDIA 105\n' + head + '227. Superintendence') == '227. Superintendence'
    # Numbers that belong to the law stay: one page number at most is dropped from a page.
    assert drop('of the Code of Civil Procedure,\n1908\n12') == 'of the Code of Civil Procedure,\n1908'
    assert drop('104 THE CONSTITUTION OF INDIA\n' + head + 'not more than\n552') == 'not more than\n552'
    assert drop('THE CONSTITUTION OF INDIA\nPREAMBLE') == 'THE CONSTITUTION OF INDIA\nPREAMBLE'


def test_wrapped_amended_and_en_dash_headings_are_found():
    text = ('\nTHE FIRST SCHEDULE\nBODY\n2. Definitions. \u2013\u2013 In this Sanhita, words mean things.\n'
            '27. Act done in good faith for benefit of child or person of unsound mind, by, or by consent of\na\n'
            'guardian.\u2014Nothing which is done in good faith is an offence.\n'
            '2[226. Power of High Courts to issue certain writs.\u2014Every High Court shall have power.\n'
            'THE FIRST SCHEDULE\n21. Amendment of the Schedule.\u2014Parliament may amend this Schedule.\n')
    docs = build.split_sections(text, 'Act', build.PDF_HEADING, 's.')
    assert [d['key'] for d in docs] == ['Act|s.2', 'Act|s.27', 'Act|s.226']        # the Schedule is left out
    assert docs[1]['label'] == ('Act, section 27: Act done in good faith for benefit of child or person of '
                                'unsound mind, by, or by consent of guardian')


def test_footnotes_are_not_headings_and_omitted_articles_are_left_out():
    text = ('\n101. Vacation of seats.\u2014(1) No person shall be a member of both Houses.\n'
            '5. Ins. by s. 2, ibid. (w.e.f. 19-5-1974).\f\n'
            '102. Disqualifications for membership.\u2014(1) A person shall be disqualified.\n'
            '4. Subs. by s. 18, ibid., for "if the High Court certifies.\u2014" (w.e.f. 1-8-1979).\f\n'
            '131A. [Exclusive jurisdiction of the Supreme Court.].\u2014Omitted by the Constitution (Forty-third Amendment) Act, 1977.\n'
            '239AA. Special provisions with respect to Delhi.\u2014(1) The Union territory of Delhi.\n'
            '325. No person to be ineligible for inclusion in, or to claim to be\nincluded in a special, electoral roll on grounds of '
            'religion, race, caste or\nsex.\u2014There shall be one general electoral roll.\n'
            '368. 1[Power of Parliament to amend the Constitution].\u2014(1) Parliament may amend it.\n')
    docs = build.split_sections(text, 'C', build.PDF_HEADING, 'Art.')
    assert [d['key'] for d in docs] == ['C|Art.101', 'C|Art.102', 'C|Art.239AA', 'C|Art.325', 'C|Art.368']
    assert docs[1]['text'].startswith('102. Disqualifications for membership.\u2014(1) A person')
    assert docs[3]['label'].endswith('on grounds of religion, race, caste or sex')
    assert docs[4]['label'] == 'C, article 368: Power of Parliament to amend the Constitution'
    assert not any('\f' in d['text'] for d in docs)


def test_every_row_of_the_limitation_schedule_is_a_section():
    text = ('\nTHE SCHEDULE\n4. Other suits by principals against Three years. When the neglect becomes known.\n'
            '27. For compensation for breach of a promise Three years. When the time specified arrives.\n'
            '35. On a bill of exchange or promissory Three years. The date of the bill or note.\nnote payable on demand.\n'
            '44. (a) On a policy of insurance when Three years. The date of the death.\n1. Subs. by Act 10 of 1969, s. 2.\n'
            '114. Appeal from an order of\nacquittal,\n117. From a decree or order of any High Thirty days. The date of the decree.\n')
    docs = build.split_sections(text, 'L', build.SCHEDULE_ROW, 'Article ', start_marker='THE SCHEDULE', max_chars=900)
    assert [d['key'] for d in docs] == [f'L|Article {n}' for n in (4, 27, 35, 44, 114, 117)]


def test_sections_that_are_not_the_law_any_more_say_so_even_when_cut_short(capsys):
    text = '2. Definitions.\u2014In this Act,\u2014\n' + '(a) the power of Parliament shall be limited;\n' * 90
    chat = real_chat()
    for key, note in acts.NOTES.items():
        noted, other = build.with_notes([{'key': key, 'text': text}, {'key': 'The Constitution of India|Art.371', 'text': text}])
        assert noted['text'].endswith(text) and other['text'] == text
        assert chat.passage(noted['text'], 'Which laws apply in Kashmir?', chat.LOWER_CHARS).startswith(f'Note: {note}')
    assert 'Notes for sections that were not found: The Arbitration' in capsys.readouterr().out     # the build log names them


def test_marks_and_chapter_headings_are_cleaned_from_the_older_acts(tmp_path, monkeypatch):
    monkeypatch.setattr(acts, 'SWALLOWED', {'The Majority Act, 1875|s.3': '3A'})
    act = {'title': 'THE MAJORITY ACT, 1875', 'sections': [
        {'section_number': 'Section 2.', 'heading': 'Savings', 'full_text': 'Nothing here affects 5*** marriage or dower* * * ; or adoption.\nCHAPTER II\nAGE OF MAJORITY'},
        {'section_number': '3.', 'heading': 'Age', 'full_text': 'A person is of age at eighteen.\n3A. How age is counted.\u2014The day of birth counts as a whole day.'}]}
    with gzip.open(tmp_path / 'acts.gz', 'wt', encoding='utf-8') as f:
        f.write(json.dumps(act) + '\n' + json.dumps({'title': 'THE FERRIES ACT, 1878', 'sections': act['sections']}))
    docs = {d['label']: d['text'] for d in build.central_acts(tmp_path / 'acts.gz')}
    assert docs['The Majority Act, 1875, section 2: Savings'].split() == 'Nothing here affects marriage or dower or adoption.'.split()
    assert docs['The Majority Act, 1875, section 3: Age'] == 'A person is of age at eighteen.'
    assert docs['The Majority Act, 1875, section 3A: How age is counted'] == 'The day of birth counts as a whole day.'
    assert len(docs) == 3                                     # the Ferries Act is not one people ask about


def test_repealed_sections_are_left_out():
    assert build.is_dead({'label': 'The Sale Of Goods Act, 1930, section 65: [Repealed.].', 'text': 'Rep. by Act 1 of 1938.'})
    assert build.is_dead({'label': 'The Motor Vehicles Act, 1988, section 140: [Omitted.]', 'text': 'Omitted by Act 32 of 2019, s. 50.'})
    assert not build.is_dead(SECTIONS[3])


def test_cited_sections_are_listed_first():
    listed = sources('Complain within a month (section 142).', SECTIONS[:2])
    assert listed == [{'label': SECTIONS[1]['label'], 'cited': True}, {'label': SECTIONS[0]['label'], 'cited': False}]


def test_act_titles_are_tidied():
    assert acts.tidy_title('THE INSOLVENCY AND BANKRUPTCY CODE, 2016 LAST UPDATE 01-6-2020') == 'The Insolvency and Bankruptcy Code, 2016'
    assert acts.tidy_title('THE CENTRAL GOODS AND SERVICES TAX ACT, 2017 (LAST UPDATED ON 17TH JUNE 2020)') == 'The Central Goods and Services Tax Act, 2017'
    assert acts.tidy_title('THE EMPLOYEES\u201f STATE INSURANCE ACT, 1948') == "The Employees' State Insurance Act, 1948"
    assert acts.is_key_act('THE INDIAN CONTRACT ACT, 1872')
    assert not acts.is_key_act('THE GOA, DAMAN AND DIU (EXTENSION OF THE CODE OF CIVIL PROCEDURE AND THE ARBITRATION ACT) ACT, 1965')


def test_replaced_acts_are_left_out():
    for title in ('THE PAYMENT OF GRATUITY ACT, 1972', 'THE MATERNITY BENEFIT ACT, 1961', 'THE INDUSTRIAL DISPUTES ACT, 1947',
                  'THE EMPLOYEES\u201f PROVIDENT FUNDS AND MISCELLANEOUS PROVISIONS ACT, 1952', 'THE INCOME-TAX ACT, 1961'):
        assert not acts.is_key_act(title)
        assert acts.tidy_title(title) in acts.REPLACED
    titles = [t for t, _ in acts.OFFICIAL_PDFS.values()] + [t for t, _, _ in acts.GAZETTE_PDFS.values()]
    assert 'The Code on Social Security, 2020' in titles and 'The Income-tax Act, 2025' in titles


def test_gazette_margin_notes_become_headings():
    margin = [('margin', 100, 490, 'Short title,'), ('margin', 112, 490, 'extent and'),
              ('margin', 124, 490, 'commencement.'), ('margin', 300, 490, '21 of 1860.')]
    assert gazette.margin_notes(margin) == [(100, 'Short title, extent and commencement.')]
    # Two notes close together, and a citation in the other margin at the same height as a line of the second.
    margin = [('margin', 100, 50, 'Manner of'), ('margin', 109, 50, 'computing income.'), ('margin', 121, 50, 'Rent under'),
              ('margin', 130, 50, 'section 9 of the 43 of 1961.'), ('margin', 143, 50, 'Income-tax Act,'), ('margin', 152, 50, '1961.')]
    assert gazette.margin_notes(margin) == [(100, 'Manner of computing income.'), (121, 'Rent under section 9 of the Income-tax Act, 1961.')]


def test_gazette_table_rows_are_not_taken_for_sections():
    # (line, section number, heading beside it): rows "1." to "3." of a table sit inside section 2.
    starts = [(0, 1, 'Short title'), (5, 2, 'Definitions'), (9, 1, ''), (10, 2, ''), (11, 3, ''),
              (40, 3, 'Definition of tax year'), (50, 4, 'Charge of income-tax'), (60, 6, 'Residence in India')]
    assert [line for line, _, _ in gazette.longest_run(starts)] == [0, 5, 40, 50, 60]


def test_printed_lines_become_one_line_for_each_clause():
    # (how far in the line starts, text): the first line of a paragraph starts 24 points further in than the rest of it.
    printed = [(24, '5. (1)(a) No person shall ride without a licence, and the'), (0, 'Board may refuse one to\u2014'),
               (72, '(i) a person under twelve;'), (72, '(ii) a person convicted of theft or of'), (48, 'cheating;'),
               (48, '(b) the fee is'), (100, 'A x B'), (24, 'where,\u2014'), (48, 'A = the days of the'), (24, 'licence; and'), (48, 'B = \u20b9 5.'),
               (24, '(2) The fines are in the Table, and a bell-'), (0, 'shaped mark is put on the licence.'),
               (200, 'TABLE'), (10, 'Sl. No. | Offence | Fine'), (10, 'A | B | C'), (10, '1. | Riding at night. | \u20b9 100'),
               (10, 'A | B | C'), (10, ' | Also without a bell. | '), (10, '2. | Racing. | \u20b9 200'),          # the next page
               (24, '(3) The Board keeps the fines.'), (150, 'CHAPTER II'), (140, 'BOATS')]
    assert gazette.paragraphs(printed).split('\n') == [
        '5. (1) (a) No person shall ride without a licence, and the Board may refuse one to\u2014',
        '(i) a person under twelve;', '(ii) a person convicted of theft or of cheating;',
        '(b) the fee is A x B', 'where,\u2014', 'A = the days of the licence; and', 'B = \u20b9 5.',
        '(2) The fines are in the Table, and a bell-shaped mark is put on the licence.',
        'TABLE', 'Sl. No. | Offence | Fine', 'A | B | C', '1. | Riding at night. Also without a bell. | \u20b9 100', '2. | Racing. | \u20b9 200',
        '(3) The Board keeps the fines.']


def test_gazette_text_keeps_its_brackets(tmp_path, monkeypatch):
    monkeypatch.setattr(build, 'download', lambda url, path: path)
    monkeypatch.setattr(acts, 'GAZETTE_PDFS', {'boats': ('The Boats Act, 2025', 'https://example.org/boats.pdf', 1)})
    text = '(1) The fee is [A] \u2013 [B].\n1. |  Rowing [as in section 2]. |  2%'
    (tmp_path / 'boats.sections.json').write_text(json.dumps([{'num': '1', 'heading': 'Fee', 'text': text}]), encoding='utf-8')
    assert build.gazette_acts(str(tmp_path))[0]['text'] == '(1) The fee is [A] \u2013 [B].\n1. | Rowing [as in section 2]. | 2%'


def site_without_its_certificate(monkeypatch, body):
    """The Gazette's website as Linux sees it. Returns a list that notes, for each try, whether the certificate was checked."""
    checked = []

    def urlopen(request, timeout, context=None):
        checked.append(context is None or context.verify_mode != ssl.CERT_NONE)
        if checked[-1]:
            raise urllib.error.URLError(ssl.SSLCertVerificationError('unable to get local issuer certificate'))
        return io.BytesIO(body)
    monkeypatch.setattr(build.urllib.request, 'urlopen', urlopen)
    return checked


def test_a_file_is_checked_by_its_sha256_where_the_certificate_cannot_be(tmp_path, monkeypatch):
    url, path = 'https://example.org/boats.pdf', str(tmp_path / 'boats.pdf')
    monkeypatch.setattr(acts, 'SHA256', {url: hashlib.sha256(b'The Boats Act').hexdigest()})
    site_without_its_certificate(monkeypatch, b'Some other Act')
    with pytest.raises(ValueError, match='SHA-256'):
        build.download(url, path)
    assert os.listdir(tmp_path) == []                                          # the wrong file is not kept
    site_without_its_certificate(monkeypatch, b'The Boats Act')
    with open(build.download(url, path), 'rb') as f:
        assert f.read() == b'The Boats Act'


def test_the_certificate_check_stays_on_for_other_files(tmp_path, monkeypatch):
    checked = site_without_its_certificate(monkeypatch, b'anything')
    with pytest.raises(urllib.error.URLError):
        build.download('https://example.org/boats.pdf', str(tmp_path / 'boats.pdf'))
    assert checked == [True] and os.listdir(tmp_path) == []


def test_every_gazette_file_has_its_sha256():
    files = {url for _, url, _ in acts.GAZETTE_PDFS.values()} | {changes.GAZETTE.format(s.file) for s in changes.SOURCES.values()}
    assert set(acts.SHA256) == files
    assert all(len(digest) == 64 and int(digest, 16) for digest in acts.SHA256.values())


def test_every_section_keeps_its_own_embedding(monkeypatch):
    # They are made in order of length, to save time, and put back in the order of the sections.
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def embed(self, texts, batch_size):
            return (np.array([ord(text[0]), len(text)]) for text in texts)
    monkeypatch.setattr('fastembed.TextEmbedding', Model)
    docs = [{'label': 'C', 'text': 'x' * 900}, {'label': 'A', 'text': 'x' * 5}, {'label': 'B', 'text': 'x' * 300}]
    assert build.embed(docs)[:, 0].tolist() == [ord('C'), ord('A'), ord('B')]


def test_a_question_gets_its_row_of_a_long_table():
    chat = real_chat()
    rows = [f'{n}. | Payment number {n} for goods of the kind the Board names in its rules, and for their carriage. | Any person. | {n}%' for n in range(1, 60)]
    rows[40] = '41. | Rent of a house. | Tenant. | 7%'
    shown = chat.passage('(1) Tax is deducted at the rates in the Table.\nTABLE\nSl. No. | Payment | Payer | Rate\n' + '\n'.join(rows), 'How much tax is deducted from rent?')
    assert len(shown) <= chat.PASSAGE_CHARS and '41. | Rent of a house. | Tenant. | 7%' in shown.split('\n')
    dates = '\n'.join(['(2) The dates are in this Table.', '1. | Companies. | 31st October.', '2. | Firms. | 31st August.', '3. | Everyone else. | 31st July.'])
    text = '(1) Every person shall file a return for each tax year.\n' + '\n'.join(f'({c}) a person who has property of the kind named in rule {n} in a tax year from 1st April, 2026, or who had it before;' for n, c in enumerate('abcdefghijklmnopqrstuvwxyz')) + '\n' + dates
    shown = chat.passage(text + '\n(3) The Board may make rules. ' * 60, 'What is the last date to file my return?')
    assert '3. | Everyone else. | 31st July.' in shown and '[...]' in shown


def test_long_sections_drop_illustrations_so_the_punishment_fits():
    chat = real_chat()
    text = ('318. Cheating.\u2014(1) Whoever deceives any person is said to cheat.\nIllustrations.\n'
            + '(a) A deceives Z and so cheats.\n' * 120
            + '(2) Whoever cheats shall be punished with imprisonment up to three years.')
    shown = chat.passage(text)
    assert 'Illustrations' not in shown and '(a) A deceives' not in shown
    assert shown.startswith('318. Cheating.') and shown.endswith('up to three years.')
    assert chat.passage('x' * 5000).endswith('[... rest of section not shown]')


def test_very_long_sections_keep_their_punishment():
    chat = real_chat()
    text = ('356. Defamation.\u2014(1) Whoever by words makes any imputation is said to defame.\n'
            + 'Exception. A true imputation made for the public good is not defamation.\n' * 60
            + '(2) Whoever defames another shall be punished with simple imprisonment up to two years.')
    shown = chat.passage(text)
    assert shown.startswith('356. Defamation.') and shown.endswith('up to two years.')
    assert len(shown) <= chat.PASSAGE_CHARS + 10


def test_long_sections_keep_the_part_the_question_asks_for():
    chat = real_chat()
    filler = 'An award may be set aside only if the party shows one of the grounds listed here. ' * 10
    text = ('34. Application for setting aside award.\u2014(1) Recourse to a Court may be made only by an application.\n'
            + '(2) ' + filler + '\n(4) ' + filler + '\n'
            + '(3) An application may not be made after three months have elapsed from receiving the award.\n'
            + '(5) ' + filler + '\n(6) ' + filler + '\n'
            + 'Explanation 1.\u2014The wages shall be calculated by dividing the monthly wages by twenty-six.')
    time_limit = chat.passage(text, 'How long do I have to challenge an award?')
    assert 'three months have elapsed' in time_limit and '[...]' in time_limit
    amount = chat.passage(text, 'How much will I get?')
    assert 'dividing the monthly wages by twenty-six' in amount
    assert len(time_limit) <= chat.PASSAGE_CHARS and len(amount) <= chat.PASSAGE_CHARS
    assert time_limit.startswith('34. Application') and amount.startswith('34. Application')


def test_only_the_best_matches_get_the_full_length():
    chat = real_chat()
    sections = [{'label': f'The Test Act, 2020, section {n}: Rule', 'text': f'{n}. Rule.\u2014' + 'A long rule. ' * 400} for n in range(1, 9)]
    sizes = [len(text) for text in chat.passages(sections)]
    assert all(size > chat.LOWER_CHARS + 100 for size in sizes[:chat.TOP_SECTIONS])
    assert all(size <= chat.LOWER_CHARS + 40 for size in sizes[chat.TOP_SECTIONS:])
    assert len(sizes) == 8 and all(s['label'] in chat.prompt_for(sections) for s in sections)


def test_long_first_sub_sections_are_split_at_their_clauses_not_cut():
    # BNSS s. 173: "signed within three days" used to fall just past a cut at 600 characters.
    chat = real_chat()
    text = ('173. Information in cognizable cases.\u2014(1) Every information may be given orally or by electronic communication, and if given\u2014\n'
            + '(i) orally, it shall be reduced to writing' + ' and be read over to the informant' * 16 + ';\n'
            + '(ii) by electronic communication, it shall be taken on record by him on being signed within three days:\n'
            + ''.join(f'({n}) ' + 'The officer may hold a preliminary enquiry with the permission of his superior. ' * 9 + '\n' for n in range(2, 7)))
    assert 'signed within three days' in chat.passage(text, 'I emailed a complaint to the police. Within how many days must I sign it?')


def test_a_main_rule_is_not_dropped_for_a_later_one_with_more_shared_words():
    # BNSS s. 187: the fifteen days in (2) lost its place to an Executive Magistrate's seven days in (6).
    chat = real_chat()
    text = ('187. Procedure.\u2014(1) ' + 'The officer shall forward the accused to the nearest Magistrate with the diary. ' * 8 + '\n'
            + '(2) The Magistrate may authorise detention for a term not exceeding fifteen days in the whole'
            + ', whether or not he has jurisdiction to try the case' * 13 + '.\n'
            + '(3) ' + 'The accused shall be released on bail if he is prepared to furnish it. ' * 12 + '\n'
            + '(6) The police may keep an arrested person in police custody for seven days'
            + ' on the order of an Executive Magistrate where no other is available' * 17 + '.')
    assert 'fifteen days in the whole' in chat.passage(text, 'How many days can the police keep an arrested person in police custody?')


def test_clauses_are_found_by_word_forms_and_kept_with_their_sub_section():
    # "lease" finds "leases" deep in a list, and the sub-section it belongs to comes with it.
    chat = real_chat()
    text = ('17. Documents of which registration is compulsory.\u2014(1) ' + 'Nothing here applies to a will. ' * 40 + '\n'
            + '(2) The following documents shall be registered, namely:\u2014\n'
            + ''.join(f'({c}) instruments of gift of immovable property executed on the stated date before two witnesses in the district;\n' for c in 'abcdefghijklmn')
            + '(o) leases of immovable property for any term exceeding one year.\n'
            + '(3) ' + 'Nothing in this section applies to a composition deed. ' * 20)
    shown = chat.passage(text, 'Do I have to register my flat papers?\nlease')
    assert '(o) leases of immovable property' in shown and '(2) The following documents' in shown
