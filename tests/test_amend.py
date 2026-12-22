"""Bringing an older Act up to date with the Acts that changed it, on a small made-up Act."""
import re

import pytest

from services import statutes
from services.statutes import amend, build, changes, gazette
from services.statutes import sources as acts

CYCLES = {
    '4': {'heading': 'Licence to ride', 'text':
          '(1) No person shall ride without a licence issued by the Board.\n'
          '(2) The Board may refuse a licence\u2014\n'
          '(a) to a person under twelve:\n'
          'Provided that a school may ask for one;\n'
          '(b) to a person of unsound mind; or\n'
          '(c) to a person convicted of theft:\n'
          'Provided that the Board shall give its reasons.\n'
          'Explanation.\u2014A person is under twelve until the twelfth birthday.\n'
          '(3) An appeal lies to the Board of Appeal within thirty days.'},
    '5': {'heading': 'Fine', 'text': 'Whoever rides without a licence shall be punished with fine which may extend to one hundred rupees.'},
    '6': {'heading': 'Powers of Board', 'text': 'The Board may make rules, and the Board may charge fees.'},
}


def change(instruction, headings=None, act=CYCLES):
    """The Act after one amending section, which must be carried out in full."""
    sections, done, failed = amend.apply(act, amend.read(instruction), headings)
    assert done and not failed, failed
    return sections


def test_words_are_replaced_added_and_omitted():
    new = change('In section 5 of the Cycles Act, 1950, for the words "one hundred rupees", the words "five hundred rupees" shall be substituted.')
    assert new['5']['text'].endswith('fine which may extend to five hundred rupees.')
    new = change('In section 4 of the principal Act, in sub-section (3), after the words "Board of Appeal", the words "or the High Court" shall be inserted.')
    assert '(3) An appeal lies to the Board of Appeal or the High Court within thirty days.' in new['4']['text']
    new = change('In the Cycles Act, 1950, in section 4, in sub-section (2), in clause (c), the words "convicted of" shall be omitted.')
    assert '(c) to a person theft:' in new['4']['text']
    assert CYCLES['5']['text'].endswith('one hundred rupees.')         # the older text itself is not touched


def test_words_everywhere_are_changed_in_the_heading_too():
    new = change('In section 6 of the principal Act, for the word "Board", wherever it occurs, the word "Authority" shall be substituted.')
    assert new['6'] == {'heading': 'Powers of Authority', 'text': 'The Authority may make rules, and the Authority may charge fees.'}


def test_a_new_clause_goes_after_the_proviso_of_the_one_before():
    new = change('In section 4 of the principal Act, in sub-section (2), after clause (a), the following clause shall be inserted, namely:\u2014 '
                 '"(aa) to a person without a cycle;".')
    lines = new['4']['text'].split('\n')
    assert lines[2:6] == ['(a) to a person under twelve:', 'Provided that a school may ask for one;', '(aa) to a person without a cycle;', '(b) to a person of unsound mind; or']


def test_replacing_or_omitting_a_clause_leaves_what_belongs_to_the_sub_section():
    new = change('In section 4 of the principal Act, in sub-section (2), for clause (c), the following clause shall be substituted, namely:\u2014 '
                 '"(c) to a person convicted of any offence:".')
    assert '(c) to a person convicted of any offence:\nProvided that the Board shall give its reasons.\nExplanation' in new['4']['text']
    new = change('In section 4 of the principal Act, in sub-section (2), clause (a) shall be omitted.')
    assert '(2) The Board may refuse a licence\u2014\n(b) to a person of unsound mind; or' in new['4']['text']


def test_a_new_proviso_goes_before_the_explanation():
    new = change('In section 4 of the principal Act, in sub-section (2), the following proviso shall be inserted, namely:\u2014 '
                 '"Provided further that no fee shall be charged.".')
    assert 'give its reasons.\nProvided further that no fee shall be charged.\nExplanation' in new['4']['text']


def test_an_explanation_or_second_proviso_is_found_by_its_place():
    new = change('In section 4 of the principal Act, in sub-section (2),\u2014 (a) in the second proviso, for the word "reasons", the words "reasons in writing" '
                 'shall be substituted; (b) in the Explanation, for the words "twelfth birthday", the words "day of that birthday" shall be substituted.')
    assert 'give its reasons in writing.' in new['4']['text'] and 'until the day of that birthday.' in new['4']['text']
    assert 'Provided that a school may ask for one;' in new['4']['text']


def test_new_sections_take_their_place_and_their_heading():
    new = change('After section 5 of the principal Act, the following sections shall be inserted, namely:\u2014 '
                 '"5A. (1) Whoever rides without a licence again shall be punished with imprisonment for one week. (2) The Board may cancel the licence. '
                 '5B. Notice of fine.\u2014The Board shall send a notice.".', headings={'5A': 'Repeated offence'})
    assert list(new) == ['4', '5', '5A', '5B', '6']
    assert new['5A'] == {'heading': 'Repeated offence', 'text': '(1) Whoever rides without a licence again shall be punished with imprisonment for one week.\n'
                                                                '(2) The Board may cancel the licence.'}
    assert new['5B'] == {'heading': 'Notice of fine', 'text': 'The Board shall send a notice.'}


def test_the_margin_heading_wins_over_words_that_only_look_like_one():
    text = '"5A. Where\u2014 (a) a rider has lied, the Board may cancel the licence.".'
    new = change('After section 5 of the principal Act, the following section shall be inserted, namely:\u2014 ' + text, headings={'5A': 'False statements'})
    assert new['5A']['heading'] == 'False statements' and new['5A']['text'].startswith('Where\u2014')


def test_sections_are_replaced_removed_and_renumbered():
    new = change('Section 6 of the principal Act shall be omitted.')
    assert list(new) == ['4', '5']
    new = change('For section 5 of the principal Act, the following section shall be substituted, namely:\u2014 "5. Nobody shall be fined.".', headings={'5': 'No fine'})
    assert new['5'] == {'heading': 'No fine', 'text': 'Nobody shall be fined.'}
    new = change('Section 5 of the principal Act shall be numbered as sub-section (1) thereof, and after sub-section (1) as so numbered, the following sub-section '
                 'shall be inserted, namely:\u2014 "(2) The fine goes to the Board.".')
    assert new['5']['text'].startswith('(1) Whoever rides') and new['5']['text'].endswith('rupees.\n(2) The fine goes to the Board.')


def test_a_list_of_instructions_keeps_its_items():
    text = ('In the Cycles Act, 1950,\u2014 (a) in section 4,\u2014 (i) in sub-section (1), for the word "Board", the word "Authority" shall be substituted; '
            '(ii) sub-section (3) shall be omitted; (b) in section 5, for the word "fine", the word "penalty" shall be substituted.')
    found = amend.read(text)
    assert [(c.item, c.path) for c in found] == [
        ('(a)(i)', [('section', '4'), ('sub-section', '1')]), ('(a)(ii)', [('section', '4'), ('sub-section', '3')]), ('(b)', [('section', '5')])]
    new = change(text)
    assert 'issued by the Authority.' in new['4']['text'] and 'appeal lies' not in new['4']['text'] and 'with penalty which' in new['5']['text']


def test_a_table_is_changed_by_row_and_column():
    fines = {'7': {'heading': 'Fines', 'text':
             '(1) The fines are\u2014\nTABLE\nSl. No. | Offence | Fine\nA | B | C\n1. | Riding at night. | \u20b9 100\n'
             '2. | (a) Riding without a bell; or (b) riding\u2014 (i) without a lamp; (ii) without a licence. | (a) \u20b9 50; (b) \u20b9 60.\n'
             'Note 1.\u2014The fines are for one offence.\nNote 2.\u2014They double for a second one.\n(2) The Board keeps the fines.'}}
    new = change('In section 7 of the principal Act, in sub-section (1), in the Table,\u2014 (a) against serial number 1, in column C, for the figures "100", the figures "500" shall be substituted; '
                 '(b) against Sl. No. 2,\u2014 (i) in column B, in clause (b), for sub-clause (i), the following shall be substituted, namely:\u2014 "(i) without a light;"; '
                 '(ii) in column C, for clauses (a) and (b), the following shall be substituted, namely:\u2014 "\u20b9 75"; '
                 '(c) in Note 2, for the word "double", the word "treble" shall be substituted.', act=fines)
    assert new['7']['text'].split('\n')[4:] == [
        '1. | Riding at night. | \u20b9 500', '2. | (a) Riding without a bell; or (b) riding\u2014 (i) without a light; (ii) without a licence. | \u20b9 75',
        'Note 1.\u2014The fines are for one offence.', 'Note 2.\u2014They treble for a second one.', '(2) The Board keeps the fines.']


def test_a_new_table_keeps_its_rows():
    new = change('In section 5 of the principal Act, after sub-section (1), the following sub-section shall be inserted, namely:\u2014 "(2) The fines are in this Table: '
                 'TABLE \u2016A | B\u2016 \u20161. | (a) By day; (b) by night.\u2016 (3) The Board keeps them.".', act={'5': {'heading': 'Fine', 'text': '(1) Whoever rides shall be fined.'}})
    assert new['5']['text'].split('\n')[1:] == ['(2) The fines are in this Table:', 'TABLE', 'A | B', '1. | (a) By day; (b) by night.', '(3) The Board keeps them.']


def test_closing_words_with_a_list_of_their_own_are_replaced_whole():
    helping = {'8': {'heading': 'Helping', 'text': 'If a person helps another\u2014\n(a) to ride without a licence; or\n(b) to race,\nhe shall be punishable,\u2014\n'
                     '(i) by day, with a fine of \u20b9 100;\n(ii) in any other case, with a fine of \u20b9 200.'}}
    new = change('In section 8 of the principal Act, for the long line, the following long line shall be substituted, namely:\u2014 "he shall be punishable\u2014 (i) at night, with prison; or (ii) with a fine.".', act=helping)
    assert new['8']['text'].split('\n')[2:] == ['(b) to race,', 'he shall be punishable\u2014', '(i) at night, with prison; or', '(ii) with a fine.']


def test_a_clause_i_can_start_with_a_list_of_its_own():
    assert amend.levels(['h', 'i', 'i', 'ii', 'j']) == [0, 0, 1, 1, 0]          # the letter (i), then (i) and (ii) inside it
    assert amend.levels(['h', 'i', 'ii', 'i']) == [0, 1, 1, 0]                  # a list inside (h), then the letter


def test_no_doubled_marks_where_old_and_new_text_meet():
    assert amend.tidy_marks('the Board,, and the Court;. or ;') == 'the Board, and the Court. or;'
    assert amend.tidy_marks('and so on...') == 'and so on...'


@pytest.mark.parametrize('instruction, why', [
    ('In section 5, for the words "two hundred rupees", the words "five hundred rupees" shall be substituted.', 'words not found'),
    ('In section 6, for the word "Board", the word "Authority" shall be substituted.', 'words found more than once'),
    ('In section 9, for the word "Board", the word "Authority" shall be substituted.', 'no section 9'),
    ('In section 4, in sub-section (7), for the word "Board", the word "Authority" shall be substituted.', 'no section (4) sub-section (7)'),
    ('In section 5, the fine shall be such as the Board may think right.', 'not understood'),
])
def test_what_cannot_be_carried_out_is_reported_and_changes_nothing(instruction, why):
    sections, done, failed = amend.apply(CYCLES, amend.read(instruction))
    assert not done and sections['5'] == CYCLES['5'] and sections['6'] == CYCLES['6']
    assert len(failed) == 1 and (failed[0][1] == why or why.endswith('sub-section (7)') and 'sub-section (7)' in failed[0][1])


def test_the_table_of_changes_holds_together():
    titles = [title for title, *_ in [*acts.OFFICIAL_PDFS.values(), *acts.GAZETTE_PDFS.values()]]
    for update in changes.UPDATES:
        assert acts.is_key_act(update.act) or update.act in titles, update
        assert update.since == '' or re.fullmatch(r'(?:\d{1,2} )?[A-Z][a-z]+ \d{4}', update.since), update
        assert all(number > 0 for number in changes.parts(update.sections))
    assert {u.by for u in changes.UPDATES} == set(changes.SOURCES)              # nothing is downloaded for no reason
    listed = {(u.by, n) for u in changes.UPDATES for n in changes.parts(u.sections)}
    assert set(changes.LEFT_OUT) | set(changes.IN_OTHER_WORDS) <= listed
    assert changes.parts('2-4 34(b) 34(c)') == {2: [''], 3: [''], 4: [''], 34: ['(b)', '(c)']}
    assert changes.left_out('6/2026', 34, '(a)(ii)') and not changes.left_out('6/2026', 34, '(b)')
    for texts in changes.IN_OTHER_WORDS.values():
        assert all(c.what for c in amend.read(texts))


def test_updated_sections_say_which_act_changed_them(monkeypatch, capsys):
    act = 'The Cycles Act, 1950'
    docs = [build.section(act, 's.', n, s['heading'], s['text']) for n, s in CYCLES.items()] + [build.section('The Boats Act, 1951', 's.', '1', 'Name', 'This is the Boats Act.')]
    monkeypatch.setattr(changes, 'SOURCES', {'1/2020': changes.Source('the First Act, 2020', '2020/1', (0, 0)), '2/2021': changes.Source('the Second Act, 2021', '2021/2', (0, 0))})
    monkeypatch.setattr(changes, 'UPDATES', [changes.Update(act, '1/2020', '2 3', '1 May 2020'), changes.Update(act, '2/2021', '7', '')])
    monkeypatch.setattr(acts, 'NOTES', {f'{act}|s.6': 'Not in force.'})
    texts = {'1/2020': {2: 'In section 5, for the word "one", the word "two" shall be substituted.', 3: 'Sections 4 and 6 shall be omitted.'},
             '2/2021': {7: 'In section 5,\u2014 (a) for the word "two", the word "six" shall be substituted; (b) for the word "goat", the word "cow" shall be substituted.'}}
    monkeypatch.setattr(build, 'amending_act', lambda by, numbers, folder: (texts[by], {}))
    new = {d['key'].split('|')[1]: d['text'] for d in build.up_to_date(docs, '') if d['key'].startswith(act)}
    assert list(new) == ['s.5', 's.6']                         # 4 is gone; 6 is kept for its note
    assert new['s.5'].startswith('Last changed by the Second Act, 2021.\nWhoever') and 'six hundred rupees' in new['s.5']
    assert new['s.6'] == CYCLES['6']['text']
    assert 'not changed by section 7 of 2/2021 (words not found)' in capsys.readouterr().out     # the build log names it


def test_the_search_skips_the_lines_that_are_for_the_answer_only():
    law = '(1) Any person may apply.\n(2) No fee is payable.'
    assert statutes.searched('Last changed by the Finance Act, 2025, from 1 October 2025.\n' + law) == law
    assert statutes.searched('Note: This Part is in force only for guarantors.\nLast changed by the Finance Act, 2025.\n' + law) == law
    assert statutes.searched('Note: Clause (q) is wider than printed.\nLast changed by the Finance Act, 2025.\n' + law) == 'Note: Clause (q) is wider than printed.\n' + law


def page(*lines):
    """A Gazette page as pdfplumber reads it: (words, left edge, top, type size) for each line."""
    return [(word, left + 20 * i, top, size) for text, left, top, size in lines for i, word in enumerate(text.split())]


def test_amending_sections_are_read_with_the_headings_in_the_margin(monkeypatch):
    pages = [page(('2 THE GAZETTE OF INDIA', 118, 60, 10), ('6. In section 5 of the Cycles Act, for "one", "two".', 140, 200, 10)),
             page(('7. After section 43H the following section, namely:\u2014', 140, 200, 10), ('Insertion of new section 43-I.', 480, 200, 8),
                  ('\u201c43-I. The Board shall keep a list, and', 160, 260, 10), ('Board to', 480, 262, 8), ('keep', 480, 272, 8), ('list.', 480, 282, 8), ('45 of 1860.', 40, 262, 8),
                  ('the sub-', 140, 290, 10), ('section shall apply.\u201d.', 140, 302, 10), ('8. Section 9 shall be omitted.', 140, 340, 10))]
    monkeypatch.setattr(gazette, 'page_words', lambda pdf_path, wanted, with_tables: pages)
    texts, headings = gazette.amending_sections('any.pdf', [7], (0, 1))
    assert texts == {7: '7. After section 43H the following section, namely:\u2014 \u201c43I. The Board shall keep a list, and the sub-section shall apply.\u201d.'}
    assert headings == {'43I': 'Board to keep list'}


def test_rows_of_a_table_of_changes_are_read_by_number(monkeypatch):
    pages = [page(('26. 1988 59 The Motor Vehicles Act', 60, 200, 10), ('In section 5, for "one",', 320, 200, 10), ('the word "two".', 320, 214, 10),
                  ('27. 1999 47 The Trade Marks Act', 60, 240, 10), ('Section 9 shall be omitted.', 320, 240, 10))]
    monkeypatch.setattr(gazette, 'page_words', lambda pdf_path, wanted, with_tables: pages)
    texts, _ = gazette.amending_sections('any.pdf', [26], (0, 0), column=(300, 999))
    assert texts == {26: 'In section 5, for "one", the word "two".'}
