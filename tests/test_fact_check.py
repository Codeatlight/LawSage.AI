from services.fact_check import unsupported_facts

NOTICE = """LEGAL NOTICE UNDER SECTION 138 OF THE NEGOTIABLE INSTRUMENTS ACT, 1881
Dated: 12 September 2025
Cheque No. 004571 dated 10 August 2025 for Rs. 2,45,000 was returned unpaid on 20/08/2025.
You are called upon to pay Rs 2,45,000 and notice charges of Rs 5,500 within 15 days."""


def kinds(summary):
    return sorted(i['kind'] for i in unsupported_facts(summary, NOTICE))


def test_faithful_summary_passes():
    summary = ('A notice under Section 138 says cheque No. 004571 for Rs 2,45,000, dated 10 August 2025, '
               'bounced on 20 August 2025. The drawer must pay Rs. 2,45,000 plus Rs 5,500.')
    assert unsupported_facts(summary, NOTICE) == []


def test_dollars_in_an_indian_document_are_flagged():
    assert kinds('The trader owes over two million dollars.') == ['currency']
    assert kinds('The trader owes $245,000.') == ['currency']


def test_amount_not_in_the_document_is_flagged():
    assert kinds('The trader owes Rs 3,00,000.') == ['amount']


def test_invented_court_is_flagged():
    assert kinds('The matter has been referred to the High Court of Rajasthan.') == ['court']
    judgment = 'IN THE HIGH COURT OF JUDICATURE AT MADRAS ... appeal dismissed.'
    assert unsupported_facts('The Madras High Court dismissed the appeal.', judgment) == []


def test_wrong_date_and_section_are_flagged():
    assert kinds('The cheque was dated 11 August 2025.') == ['date']
    assert kinds('The notice is under Section 420.') == ['section']


def test_date_formats_match_each_other():
    assert unsupported_facts('It bounced on August 20, 2025 and the notice is dated 12th Sept 2025.', NOTICE) == []


def test_act_not_in_the_document_is_flagged():
    assert kinds('It cites the Prevention of Harassment Act, 1972.') == ['act']
    assert unsupported_facts('It is a notice under the Negotiable Instruments Act, 1881.', NOTICE) == []
