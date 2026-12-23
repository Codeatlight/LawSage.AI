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
    assert unsupported_facts('See the Negotiable Instruments Act, 1881. The NI Act and this Act apply.', NOTICE) == []


def test_an_act_named_without_its_year_must_be_in_the_document_too():
    document = 'The Negotiable Instru-\nments Act and the Maharashtra Rent Control Act, 1999 apply to this contract.'
    assert unsupported_facts('The Negotiable Instruments Act and the Rent Act apply.', document) == []
    for made_up in ('Contract Act', 'IT Act', 'Karnataka Rent Control Act, 1999'):
        assert unsupported_facts(f'The {made_up} applies.', document) == [{'kind': 'act', 'text': made_up}]


AGREEMENT = """This Rent Agreement is made on 5 April 2026 at Pune between Mrs. ASHA KULKARNI (the "Landlord")
and Mr. Rohan Mehta (the "Tenant") for Flat 402. It runs for eleven (11) months from 1 May 2026.
The rent is Rs. 22,000/- (Rupees Twenty Two Thousand only), and rises by eight percent (8%) on renewal.
The deposit of Rs 66,000 is refunded within fifteen (15) days. Either party may give two months' notice.
|Item|Rs in lakh|Notice in days|
|Shop|2.45|45|
Sections 138, 141 and 142 of the Act apply, and so does the Non-Disclosure Agreement of 2025."""


def found(summary, document=AGREEMENT):
    return [(i['kind'], i['text']) for i in unsupported_facts(summary, document)]


def test_the_same_facts_in_other_words_pass():
    assert found('Mr Rohan Mehta rents Flat 402 from Asha Kulkarni for 11 months at Rs 22,000 a month, with an 8% rise. '
                 'The deposit of Rs 0.66 lakh comes back in 15 days; the notice period is 2 months. The shop costs Rs 2.45 lakh, '
                 'with 45 days of notice. Section 142 applies, and the NDA of 2025.') == []


def test_wrong_facts_of_every_kind_are_flagged():
    assert found('The rent runs for 24 months.') == [('length of time', '24 months')]
    assert found('It is refunded within thirty days.') == [('length of time', 'thirty days')]
    assert found('The rent rises by 18 per cent.') == [('percentage', '18 per cent')]
    assert found('The deposit is 6.6 lakh rupees.') == [('amount', '6.6 lakh rupees')]
    assert found('The rent is twenty-five thousand rupees.') == [('amount', 'twenty-five thousand rupees')]
    assert found('The tenant is Rahul Mehta.') == [('name', 'Rahul Mehta')]
    assert found('Disputes go to the courts at Mumbai.') == [('name', 'Mumbai')]
    assert found('It is for Flat 204.') == [('number', '204')]
    assert found('Article 21 applies.') == [('article', 'Article 21')]
    assert found('The rent is Rs 500.', 'The fee is $500 a month.') == [('currency', 'Rs')]


def test_another_state_in_the_name_of_a_court_is_flagged():
    judgment = 'IN THE HIGH COURT OF JUDICATURE AT MADRAS ... appeal dismissed.'
    assert found('The High Court of Rajasthan dismissed the appeal.', judgment) == [('court', 'High Court of Rajasthan')]


def test_an_ordinary_word_that_starts_a_sentence_is_not_a_name():
    assert found('Overall, the agreement is short. Additionally, rent is due.') == []
