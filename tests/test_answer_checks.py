"""The checks on a chat answer: the Act beside a section number, amounts and time limits, court cases,
web addresses and phone numbers; and the notes put beside sections."""
import types

import pytest

from services.contacts import HELPLINES, SUGGESTED_SITES, only_official
from services.statutes.citations import cases, cases_from_memory, same_act, sources, unchecked
from services.statutes.figures import figures, not_in_law
from services.statutes.notes import NOTES, with_note_in_text, with_notes
from services import statutes
from test_statutes import NI, SECTIONS, real_chat

CHEQUE = SECTIONS[:2]                       # sections 138 and 142 of the Negotiable Instruments Act
SALE = {'key': 'The Sale of Goods Act, 1930|s.58', 'label': 'The Sale of Goods Act, 1930, section 58: Specific performance',
        'text': 'In any suit for breach of contract to deliver specific goods, the court may direct that the contract be performed.'}
WOMEN = {'key': 'The Protection of Women From Domestic Violence Act, 2005|s.31',
         'label': 'The Protection of Women From Domestic Violence Act, 2005, section 31: Penalty for breach of protection order',
         'text': 'imprisonment which may extend to one year, or with fine which may extend to\ntwenty thousand rupees ... '
                 'charges under section 498A of the\nIndian Penal Code or under section 18 of that Act'}


@pytest.mark.parametrize('answer', [
    'Send it within 30 days (section 138 of the Negotiable Instruments Act, 1881).',
    'Under the **Negotiable Instruments Act, 1881, section 138**, send a notice.',
    'NI Act section 138 and s. 142 NI Act apply.',
    'Section 138 (dishonour of a cheque) of the Negotiable Instruments Act applies.',
    'Section 138, clause (b) of the Negotiable Instruments Act\u202f1881 applies.',
    'Sections 138 and 142 of the Act apply.',
    'Section 138 applies; sub-section 2 and sub\u2011section 7 do not.',
    'Cheque cases: section 138.',
    'Negotiable Instruments Act, 1881, \u00a7 138 and \u00a7\u00a7 138, 142 apply.',
    '**Rule**\nNegotiable Instruments Act, 1881, section 138: 30 days.',
    '## Legal Basis\nUnder Negotiable Instruments Act, section 138',
    'Fifteen days (Negotiable Instruments Act, 1881, 138(c)).',
    'Fifteen days, not 30 (NI Act, 138).',
    'Fifteen days (Negotiable Instruments Act 138(c); NI Act 142).',
    'Section 138 of the Negotiabel Instruments Act, 1881 applies.',        # as a model once misspelled another Act
])
def test_the_right_act_passes(answer):
    assert unchecked(answer, CHEQUE) == []


@pytest.mark.parametrize('answer, flagged', [
    ('Section 138 of the Bharatiya Nyaya Sanhita, 2023 covers it.', 'section 138 of the Bharatiya Nyaya Sanhita, 2023'),
    ('Under the Indian Contract Act, 1872, section 138 it is void.', 'section 138 of the Indian Contract Act, 1872'),
    ('Register it under section 138 BNS.', 'section 138 of the BNS'),
    ('Fifteen days (BNS, \u00a7\u202f138).', 'section 138 of the BNS'),
    ('See section 138 of the Negotiable Instruments Act, 1981.', 'section 138 of the Negotiable Instruments Act, 1981'),
    ('Section 420 of the Indian Penal Code applies.', 'section 420'),
    ('Up to three years (B.N.S., 138(2)).', 'section 138 of the BNS'),
    ('Register it (NI Act 138; Transfer of Property Act 138(d)).', 'section 138 of the Transfer of Property Act'),
    ('BNS 2023, section 138 applies for 15 days.', 'section 138 of the BNS'),
    ('IPC 420 applied until 2024.', 'section 420'),
])
def test_the_wrong_act_is_flagged(answer, flagged):
    assert unchecked(answer, CHEQUE) == [flagged]


def test_an_act_named_inside_the_law_text():
    # What an answer of 22 December 2026 said, and what the law says.
    assert unchecked('Section 498A of the Bharatiya Nyaya Sanhita, 2023', [WOMEN]) == ['section 498A of the Bharatiya Nyaya Sanhita, 2023']
    assert unchecked('Section 498A of the Indian Penal Code, or section 498A IPC', [WOMEN]) == []
    assert unchecked('Section 18 of the Dowry Prohibition Act, 1961', [WOMEN]) == []      # "that Act": it does not say here which


@pytest.mark.parametrize('name, title, same', [
    ('Contract Act', 'The Indian Contract Act, 1872', True),
    ('CrPC', 'Code of Criminal Procedure, 1973', True),
    ('Cr.P.C.', 'Code of Criminal Procedure, 1973', True),
    ('Civil Procedure Code', 'The Code of Civil Procedure, 1908', True),
    ('Domestic Violence Act, 2005', 'The Protection of Women From Domestic Violence Act, 2005', True),
    ('Motor Vehicle Act', 'The Motor Vehicles Act, 1988', True),
    ('IT Act', 'The Information Technology Act, 2000', True),
    ('IT Act', 'The Income-tax Act, 2025', True),
    ('Hindu Succession (Amendment) Act, 2005', 'The Hindu Succession Act, 1956', True),
    ('Constitution', 'The Constitution of India', True),
    ('BNSS', 'The Bharatiya Nyaya Sanhita, 2023', False),
    ('Income-tax Act, 1961', 'The Income-tax Act, 2025', False),
    ('Payment of Wages Act', 'The Code on Wages, 2019', False),
    ('Specific Relief Act', 'The Sale of Goods Act, 1930', False),
])
def test_names_of_acts(name, title, same):
    assert same_act(name, title) is same


def test_only_the_named_act_is_shown_as_the_source():
    listed = sources('The Specific Relief Act, 1963, section 58 allows it.', [SALE])
    assert listed == [{'label': SALE['label'], 'cited': False}]
    assert sources('Section 58 of the Sale of Goods Act allows it.', [SALE])[0]['cited'] is True
    assert sources('Section 58 allows it.', [SALE])[0]['cited'] is True
    # The second mention of section 58 means the same Act as the first.
    assert sources('Specific Relief Act, 1963, s. 58(1) allows it. See also s. 58(2).', [SALE])[0]['cited'] is False


DAY, YEAR = 24, 12


@pytest.mark.parametrize('text, expected', [
    ('twenty-four hours', {('hours', 24)}),
    ('twenty-one  years', {('months', 21 * YEAR)}),
    ('Fines: 5\n10 years', {('months', 120)}),
    ('one hundred and twenty days', {('hours', 120 * DAY)}),
    ('**30\u202fdays**', {('hours', 30 * DAY)}),
    ('a 15\u2011day notice', {('hours', 15 * DAY)}),
    ('two working days', {('hours', 2 * DAY)}),
    ('24 months', {('months', 24)}),
    ('two years', {('months', 24)}),
    ('three to seven years', {('months', 36), ('months', 84)}),
    ('3\u20137 years', {('months', 36), ('months', 84)}),
    ('section 138 and 15 days', {('hours', 15 * DAY)}),
    ('ten thousand rupees', {('rupees', 10000)}),
    ('\u20b9\u202f10,000', {('rupees', 10000)}),
    ('Rs. 10,000/-', {('rupees', 10000)}),
    ('\u20b92\u202f00\u202f000', {('rupees', 200000)}),
    ('Rs 5 100 000', {('rupees', 5100000)}),
    ('\u20b910\u202f000', {('rupees', 10000)}),
    ('one lakh and fifty thousand rupees', {('rupees', 150000)}),
    ('\u20b91.5 lakh', {('rupees', 150000)}),
    ('up to 1 lakh', {('rupees', 100000)}),
    ('Rs 2.45 lakh', {('rupees', 245000)}),
    ('fifteen (15) days', {('hours', 15 * DAY)}),
    ('11 (eleven) months', {('months', 11)}),
    ('two thousand crore rupees', {('rupees', 2 * 10 ** 10)}),
    ('\u20b95,000 to \u20b910,000', {('rupees', 5000), ('rupees', 10000)}),
    ('\u20b91\u20132 lakh', {('rupees', 100000), ('rupees', 200000)}),
    ('\u20b95,000 and 3 years', {('rupees', 5000), ('months', 36)}),
    ('Sanhita, 2023, section 80(2), helpline 1930, a few days, the seventh year, one-third', set()),
])
def test_figures_are_read_in_words_and_digits(text, expected):
    assert set(figures(text)) == expected


def test_figures_that_are_not_in_the_law_are_flagged():
    assert not_in_law('Up to one year, or a fine of \u20b920,000.', [WOMEN]) == []
    assert not_in_law('Up to 12 months, or a fine of \u20b950,000, within 15 days.', [WOMEN]) == ['15 days', '\u20b950,000']
    assert not_in_law('Send it within 30 days; complain within 1 month.', CHEQUE) == []
    assert not_in_law('The first \u20b90 to \u20b94,00,000 is free of tax: \u20b90.', CHEQUE) == ['4,00,000']
    wages = {**SALE, 'text': 'before the expiry of the seventh day of the succeeding month, or within a week'}
    assert not_in_law('The 7-day limit; at most 1 week.', [wages]) == []


def test_figures_from_the_question_are_not_flagged():
    question = 'My flat mate owes me Rs 40,000 for 7 months. What can I do?'
    assert not_in_law('Send a notice for the \u20b940,000 owed for 7 months.', CHEQUE, question) == []


def test_made_up_web_addresses_are_taken_out():
    text = 'File it on the e\u2011Daakhil portal (https://consumercomplaints.gov.in) or at www.rti-help.in/apply.'
    assert only_official(text) == ("File it on the e\u2011Daakhil portal or at [web address removed: not on LawSage's "
                                   "list of official sites]")


def test_official_web_addresses_stay():
    text = 'Use cybercrime.gov.in, https://www.nalsa.gov.in/lsa or services.ecourts.gov.in. Pay Rs.500 i.e. the fee under s.5(1).'
    assert only_official(text) == text
    assert only_official('Complain at e\u2011jagriti.gov.in.') == 'Complain at e-jagriti.gov.in.'      # a hyphen that can be copied
    assert only_official('nalsa.gov.in.example.com') != 'nalsa.gov.in.example.com'


@pytest.mark.parametrize('text', [
    'Call 112, dial 100 or call the women helpline 181 (24 hours).',
    'The consumer helpline is 1915 or 1800-11-4000; the 15100 helpline gives free legal aid.',
    'A fine of Rs 9876 or \u20b91,800. Call a meeting within 180 days under section 138 of the Act, 2019.',
    'You can call witnesses under section 254. He may recall 500 people. It cost Rs. 18004567 in all.',
])
def test_official_numbers_and_ordinary_figures_stay(text):
    assert only_official(text) == text


@pytest.mark.parametrize('text, number', [
    ('Senior citizens: 1800\u2011121\u20119999 (helpline)', '1800\u2011121\u20119999'),
    ('Call the helpline 1091 at once.', '1091'),
    ('Dial 1800 22 3333 for help.', '1800 22 3333'),
    ('Phone 011-23385368 today.', '011-23385368'),
    ('Write to them on 98765 43210.', '98765 43210'),
    ('The 1955 helpline takes complaints.', '1955'),
])
def test_made_up_phone_numbers_are_taken_out(text, number):
    assert only_official(text) == text.replace(number, "[phone number removed: not on LawSage's list of official helplines]")


def test_a_phone_number_from_the_question_stays():
    assert only_official('Block 98765 43210 and report it.', 'I get calls from 9876543210') == 'Block 98765 43210 and report it.'
    assert '98765' not in only_official('Block 98765 43210 and report it.', 'I get calls from 9876500000')


@pytest.mark.parametrize('text, named', [
    ('In **Kesavananda Bharati v. State of Kerala** (1973) the court held so.', ['Kesavananda Bharati v. State of Kerala']),
    ('See M/s Indian Oil Corporation Ltd. vs. State of U.P., 2005', ['M/s Indian Oil Corporation Ltd. v. State of U.P']),
    ('Vishaka v. State of Rajasthan and Shreya Singhal versus Union of India', ['Vishaka v. State of Rajasthan', 'Shreya Singhal v. Union of India']),
    ('A landlord v tenant dispute; CHAPTER V Of offences; Part V The Union', []),
])
def test_court_cases_are_found(text, named):
    assert cases(text) == named


def test_a_case_that_is_not_in_the_law_text_is_flagged():
    struck = {**SALE, 'text': 'Struck down by the Supreme Court in Shreya Singhal v. Union of India, (2015) 5 SCC 1.'}
    answer = 'Shreya Singhal v. Union of India struck it down, and so did S. R. R. vs. State of Karnataka.'
    assert cases_from_memory(answer, [struck]) == ['the court case "S. R. R. v. State of Karnataka"']
    assert cases_from_memory(answer, [struck], 'What does S. R. R. v. State of Karnataka say?') == []
    assert cases_from_memory('Shreya Singhal and Others v. Union of India', [struck]) == []


def test_the_instructions_name_the_right_place_and_only_official_sites():
    prompt = real_chat().SYSTEM_PROMPT
    assert all(number in prompt for number in HELPLINES)
    assert 'Never name a court case or judgment that is not in the passages' in prompt
    assert 'a written complaint to the magistrate, not an FIR, for a bounced cheque or defamation' in prompt
    assert all(site in prompt for site in SUGGESTED_SITES)
    assert only_official(prompt) == prompt


def test_the_model_is_told_the_date():
    from datetime import datetime
    chat = real_chat()
    now = datetime.now(chat.INDIA)
    assert all(f'Today is {now.day} {now:%B %Y}.' in chat.prompt_for(sections) for sections in ([], CHEQUE))


def test_ask_flags_figures_and_takes_out_addresses(monkeypatch):
    chat = real_chat()
    monkeypatch.setattr(chat.statutes, 'find', lambda q, k, terms: SECTIONS[:2])
    monkeypatch.setattr(chat.statutes, 'available', lambda: True)
    monkeypatch.setattr(chat, 'legal_terms', lambda q: '')
    monkeypatch.setattr(chat, 'complete', lambda messages, **kw: (
        'Notice within 30 days (section 138 of the Negotiable Instruments Act). For less than \u20b920,000 go to www.cheque-court.in. '
        'So held in Asha Traders v. State of Goa. Helpline: 1091.'))
    result = chat.ask('Cheque bounced?')
    assert result['unchecked'] == ['the court case "Asha Traders v. State of Goa"', '\u20b920,000']
    assert '1091' not in result['answer']
    assert 'cheque-court' not in result['answer'] and f'{NI}, section 138' in result['sources'][0]['label']


def test_the_place_to_complain_is_put_beside_the_section():
    noted, plain = with_notes(CHEQUE)
    assert noted['note'].startswith('To complain about a bounced cheque, the payee files a written complaint in the court of a magistrate')
    assert noted['text'] == CHEQUE[0]['text'] and plain == CHEQUE[1]
    # What the note says may be cited, and its figures are not flagged.
    law = with_note_in_text([noted])
    assert unchecked('Complain within one month (section 142).', law) == [] == not_in_law('within 1 month, after 15 days', law)


def test_a_section_only_a_note_names_is_listed_too(monkeypatch):
    # "What is the fine for driving without a licence?" finds section 182, whose note names section 181.
    act = 'The Motor Vehicles Act, 1988'
    disqualified, unlicensed, other = [{'key': f'{act}|s.{n}', 'label': f'{act}, section {n}: {title}', 'text': text} for n, title, text in [
        ('182', 'Offences relating to licences', 'Whoever, being disqualified, drives shall be punishable with fine of ten thousand rupees.'),
        ('181', 'Driving vehicles in contravention of section 3 or section 4', 'imprisonment for a term which may extend to three months, or with fine of five thousand rupees, or with both.'),
        ('184', 'Driving dangerously', 'imprisonment for a term which may extend to one year.')]]
    chat = real_chat()
    monkeypatch.setattr(chat.statutes, 'find', lambda q, k, terms: [disqualified])
    monkeypatch.setattr(chat.statutes, 'available', lambda: True)
    monkeypatch.setattr(chat.statutes, 'library', lambda: types.SimpleNamespace(sections=[disqualified, unlicensed, other]))
    monkeypatch.setattr(chat, 'legal_terms', lambda q: '')
    monkeypatch.setattr(chat, 'complete', lambda messages, **kw: 'The fine is \u20b95,000 (section 181 of the Motor Vehicles Act, 1988).')
    result = chat.ask('What is the fine for driving without a licence?')
    assert [(s['label'], s['cited']) for s in result['sources']] == [(unlicensed['label'], True), (disqualified['label'], False)]
    assert result['unchecked'] == []
    monkeypatch.setattr(chat, 'complete', lambda messages, **kw: 'Rs 10,000 (section 182 of the Motor Vehicles Act, 1988).')
    monkeypatch.setattr(chat.statutes, 'library', None)                   # not opened when no note is needed
    assert [s['label'] for s in chat.ask('And when disqualified?')['sources']] == [disqualified['label']]


def test_a_note_for_several_sections_is_given_once():
    cheating = [{**SALE, 'key': f'The Bharatiya Nyaya Sanhita, 2023|s.{n}'} for n in ('319', '318')]
    first, second = with_notes(cheating)
    assert 'section 318(4) applies: up to seven years' in first['note'] and second == cheating[1]


def test_the_notes_come_last_and_win_over_the_printed_text():
    chat = real_chat()
    prompt = chat.prompt_for(with_notes(CHEQUE))
    assert prompt.index('section 142: Cognizance') < prompt.index('answer by the note') < prompt.index('there is no FIR')
    assert 'answer by the note' not in chat.prompt_for(CHEQUE[1:])


@pytest.mark.parametrize('question, when', [
    ('In March 2023 a man cheated me.', 'March 2023'),
    ('On 12/05/2024 he hit me.', '12/05/2024'),
    ('He has beaten me since 2010.', '2010'),
    ('He cheated me in July 2024.', None),
    ('Is dowry a crime under the Dowry Prohibition Act, 1961?', None),
    ('I paid him in 2000 rupees notes.', None),
])
def test_a_crime_from_before_the_new_code(question, when):
    cheating = {**SALE, 'key': 'The Bharatiya Nyaya Sanhita, 2023|s.318'}
    note = with_notes([cheating], question)[0]['note']
    assert (f'The question mentions {when}. If the crime was committed before 1 July 2024' in note) == bool(when)
    assert 'note' not in with_notes([SALE], question)[0]                # not about crime


def test_the_notes_are_for_sections_in_the_library():
    from services.statutes.build import DATA_DIR
    library = statutes.load(DATA_DIR)
    if not library.sections:
        pytest.skip('the law library is not built here')
    assert set(NOTES) <= {s['key'] for s in library.sections}


def test_the_home_page_names_the_model_that_answers(client):
    page = client.get('/').get_data(as_text=True)
    assert 'gpt-oss-120b, an open model run by Groq' in page and 'TinyLlama' not in page
