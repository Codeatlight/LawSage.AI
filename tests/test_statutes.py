"""Law search, the grounded prompt and the citation check, with a small made-up library."""
import importlib.util
import os

import numpy as np

from conftest import BACKEND
from services import statutes
from services.statutes import build, gazette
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
    assert expand('What is GDP?') == 'What is GDP?'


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
    assert chat.prompt_for([], have_library=False) == chat.SYSTEM_PROMPT


def test_ask_returns_sources_and_flags_unsupported_citations(monkeypatch):
    chat = real_chat()
    seen = {}
    monkeypatch.setattr(chat.statutes, 'find', lambda q, terms='': seen.update(terms=terms) or SECTIONS[:2])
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
    assert seen['terms'] == 'dishonour of cheque'


class FakeGroq:
    """Stands in for the Groq client: replies with `reply`, or raises `error`."""
    def __init__(self, reply='', error=None):
        self.reply, self.error, self.calls = reply, error, 0
        self.chat = self.completions = self

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs):
        self.calls += 1
        if self.error:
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


def test_search_goes_ahead_without_terms_when_the_small_model_fails(monkeypatch):
    from services import llm
    from services.statutes import terms
    monkeypatch.setattr(llm, '_client', lambda: FakeGroq(error=TimeoutError()))
    assert terms.legal_terms('Cheque bounced?') == ''
    fake = FakeGroq(reply='dishonour of cheque')
    monkeypatch.setattr(llm, '_client', lambda: fake)
    monkeypatch.setenv('GROQ_SEARCH_MODEL', '')      # turned off: no request at all
    assert terms.legal_terms('Cheque bounced?') == '' and fake.calls == 0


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


def test_gazette_table_rows_are_not_taken_for_sections():
    # (line, section number, heading beside it): rows "1." to "3." of a table sit inside section 2.
    starts = [(0, 1, 'Short title'), (5, 2, 'Definitions'), (9, 1, ''), (10, 2, ''), (11, 3, ''),
              (40, 3, 'Definition of tax year'), (50, 4, 'Charge of income-tax'), (60, 6, 'Residence in India')]
    assert [line for line, _, _ in gazette.longest_run(starts)] == [0, 5, 40, 50, 60]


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
    filler = '(2) An award may be set aside only if the party shows one of the grounds listed here. ' * 8
    text = ('34. Application for setting aside award.\u2014(1) Recourse to a Court may be made only by an application.\n'
            + filler + '\n' + filler.replace('(2)', '(4)') + '\n'
            + '(3) An application may not be made after three months have elapsed from receiving the award.\n'
            + filler.replace('(2)', '(5)') + '\n'
            + 'Explanation 1.\u2014The wages shall be calculated by dividing the monthly wages by twenty-six.')
    time_limit = chat.passage(text, 'How long do I have to challenge an award?')
    assert 'three months have elapsed' in time_limit and '[...]' in time_limit
    amount = chat.passage(text, 'How much will I get?')
    assert 'dividing the monthly wages by twenty-six' in amount
    assert len(time_limit) <= chat.PASSAGE_CHARS and len(amount) <= chat.PASSAGE_CHARS
    assert time_limit.startswith('34. Application') and amount.startswith('34. Application')
