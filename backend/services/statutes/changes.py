"""What Parliament has changed in the library's Acts since the copies of them were made.

The open-laws copy of the older Acts stops at about 2020, and the Income-tax Act, 2025 is read
as it was passed. Every Act of Parliament from 2018 to 12 December 2026 was checked for changes
to an Act in the library; those the copies lack are listed here. build.py downloads each
amending Act from the Gazette of India and amend.py carries out its instructions, so no law
text is stored here.

Only changes in force are listed. Many amending Acts start in parts, on dates the government
fixes by notification, so `sections` names the parts as the notifications do.

To add a new one: its Gazette file and pages go in SOURCES, the SHA-256 of that file in
GAZETTE_SHA256 (sources.py), and what it changes in UPDATES. The build prints every
instruction it could not carry out.
"""
import re
from collections import namedtuple

GAZETTE = 'https://egazette.gov.in/WriteReadData/{}.pdf'

# file: year and number on the Gazette site. pages: the first and last to read, counted from 0.
# column: some Acts are one long table of changes to many Acts; the left and right edge of its
# column of changes, in points. Each row is read by its number (or the year of the Act it changes).
Source = namedtuple('Source', 'title file pages column', defaults=[None])
SOURCES = {
    '6/2019': Source('the Personal Laws (Amendment) Act, 2019', '2019/198303', (1, 1)),
    '23/2019': Source('the Finance (No. 2) Act, 2019', '2019/209695', (35, 44)),
    '33/2019': Source('the Arbitration and Conciliation (Amendment) Act, 2019', '2019/210414', (3, 6)),
    '34/2019': Source('the Jammu and Kashmir Reorganisation Act, 2019', '2019/210407', (38, 40), (300, 999)),
    '12/2020': Source('the Finance Act, 2020', '2020/218938', (55, 57)),
    '17/2020': Source('the Insolvency and Bankruptcy Code (Second Amendment) Act, 2020', '2020/221917', (0, 1)),
    '38/2020': Source('the Taxation and Other Laws (Relaxation and Amendment of Certain Provisions) Act, 2020', '2020/222110', (38, 38)),
    '3/2021': Source('the Arbitration and Conciliation (Amendment) Act, 2021', '2021/225832', (0, 1)),
    '13/2021': Source('the Finance Act, 2021', '2021/226208', (60, 63)),
    '23/2021': Source('the Juvenile Justice (Care and Protection of Children) Amendment Act, 2021', '2021/228833', (0, 5)),
    '26/2021': Source('the Insolvency and Bankruptcy Code (Amendment) Act, 2021', '2021/228942', (1, 17)),
    '33/2021': Source('the Tribunals Reforms Act, 2021', '2021/228989', (4, 13)),
    '6/2022': Source('the Finance Act, 2022', '2022/234693', (60, 64)),
    '8/2023': Source('the Finance Act, 2023', '2023/244830', (55, 63)),
    '18/2023': Source('the Jan Vishwas (Amendment of Provisions) Act, 2023', '2023/248047', (19, 61), (284, 999)),
    '22/2023': Source('the Digital Personal Data Protection Act, 2023', '2023/248045', (18, 20)),
    '30/2023': Source('the Central Goods and Services Tax (Amendment) Act, 2023', '2023/248183', (1, 1)),
    '48/2023': Source('the Central Goods and Services Tax (Second Amendment) Act, 2023', '2023/250951', (0, 1)),
    '8/2024': Source('the Finance Act, 2024', '2024/252143', (24, 25)),
    '15/2024': Source('the Finance (No. 2) Act, 2024', '2024/256436', (56, 65)),
    '7/2025': Source('the Finance Act, 2025', '2025/262125', (43, 46)),
    '37/2025': Source('the Repealing and Amending Act, 2025', '2025/268699', (5, 6), (275, 999)),
    '4/2026': Source('the Finance Act, 2026', '2026/271439', (29, 77)),
    '6/2026': Source('the Insolvency and Bankruptcy Code (Amendment) Act, 2026', '2026/271594', (1, 36)),
    '8/2026': Source('the Jan Vishwas (Amendment of Provisions) Act, 2026', '2026/271642', (11, 154), (260, 999)),
    '17/2026': Source('the Tribunals Reforms Act, 2026', '2026/275447', (13, 14), (0, 390)),
    '107th': Source('the Constitution (One Hundred and Seventh Amendment) Act, 2026', '2026/278682', (0, 3)),
}

_ARBITRATION = 'The Arbitration and Conciliation Act, 1996'
_CONSTITUTION = 'The Constitution of India'
_CONSUMER = 'The Consumer Protection Act, 2019'
_COPYRIGHT = 'The Copyright Act, 1957'
_GST = 'The Central Goods and Services Tax Act, 2017'
_INCOME_TAX = 'The Income-tax Act, 2025'
_INSOLVENCY = 'The Insolvency and Bankruptcy Code, 2016'
_MOTOR = 'The Motor Vehicles Act, 1988'
_SUCCESSION = 'The Indian Succession Act, 1925'
_TRADE_MARKS = 'The Trade Marks Act, 1999'

# In order of time, for each Act. sections: '2-4 34(b)' is sections 2, 3 and 4 and part (b) of
# section 34. since: when the new text counts from, which Parliament sometimes back-dates.
Update = namedtuple('Update', 'act by sections since')
UPDATES = [Update(*u) for u in [
    (_ARBITRATION, '33/2019', '10', '12 October 2023'),
    (_ARBITRATION, '3/2021', '3 4', '12 October 2023'),      # section 3 replaces one that the line above adds
    (_ARBITRATION, '3/2021', '2', '23 October 2015'),
    (_CONSTITUTION, '107th', '2-9', '12 December 2026'),
    (_CONSUMER, '33/2021', '30', '4 April 2021'),
    (_CONSUMER, '17/2026', '12', '25 August 2026'),
    (_COPYRIGHT, '33/2021', '10', '4 April 2021'),
    (_COPYRIGHT, '18/2023', '13', '1 August 2024'),
    (_COPYRIGHT, '8/2026', '23', '15 June 2026'),
    (_GST, '23/2019', '93-96 98 99 101 102 111 112', '1 January 2020'),
    # The National Appellate Authority for Advance Ruling. India Code prints these as law, but the
    # notification of 1 January 2020 left them out and no later one was found: no date is given.
    (_GST, '23/2019', '92 104-110', ''),
    (_GST, '38/2020', '7', '31 March 2020'),
    (_GST, '12/2020', '118 125 129 130', '30 June 2020'),
    (_GST, '23/2019', '100', '1 September 2020'),
    (_GST, '23/2019', '97', '10 November 2020'),
    (_GST, '12/2020', '119-124 126 127', '1 January 2021'),
    (_GST, '13/2021', '108 112', '1 July 2017'),
    (_GST, '13/2021', '110 111', '1 August 2021'),
    (_GST, '13/2021', '109 113-121', '1 January 2022'),
    (_GST, '6/2022', '111', '1 July 2017'),
    (_GST, '6/2022', '110(c)', '5 July 2022'),
    (_GST, '6/2022', '100-109 110(a) 110(b) 110(d) 112-114', '1 October 2022'),
    (_GST, '8/2023', '140', '1 July 2017'),
    (_GST, '8/2023', '149-154', '1 August 2023'),
    (_GST, '8/2023', '137-139 141-148 155-158', '1 October 2023'),
    (_GST, '30/2023', '2 3', '1 October 2023'),
    (_GST, '48/2023', '2', '28 December 2023'),
    (_GST, '15/2024', '118 147', '1 July 2017'),
    (_GST, '15/2024', '144', '1 October 2023'),
    (_GST, '15/2024', '142 148', '27 September 2024'),
    (_GST, '8/2024', '13', '1 October 2024'),
    (_GST, '15/2024', '114-117 119-141 143 145 146', '1 November 2024'),
    (_GST, '8/2024', '11 12', '1 April 2025'),
    (_GST, '7/2025', '121(i) 125', '1 April 2025'),
    (_GST, '7/2025', '124', '1 July 2017'),
    (_GST, '7/2025', '121(ii) 121(iii) 122 123 126-132', '1 October 2025'),
    (_GST, '4/2026', '156', '1 April 2026'),
    (_GST, '4/2026', '153-155', '1 November 2026'),
    ('The Code of Civil Procedure, 1908', '37/2025', '1908', '20 December 2025'),
    ('The Hindu Marriage Act, 1955', '6/2019', '5', '1 March 2019'),
    (_SUCCESSION, '37/2025', '1925', '20 December 2025'),
    (_SUCCESSION, '8/2026', '6', '19 June 2026'),
    ('The Information Technology Act, 2000', '18/2023', '32', '30 November 2023'),
    (_INCOME_TAX, '4/2026', '35-86 88-122', '1 April 2026'),
    (_INCOME_TAX, '17/2026', '14', '25 August 2026'),
    (_INCOME_TAX, '4/2026', '87', '1 October 2026'),
    (_INSOLVENCY, '17/2020', '2 3', '5 June 2020'),
    (_INSOLVENCY, '26/2021', '3-17', '4 April 2021'),
    (_INSOLVENCY, '6/2026', '2-6 8-39 41 43 44 46 48-59 61-66 68-70 72', '26 May 2026'),
    ('The Juvenile Justice (Care and Protection of Children) Act, 2015', '23/2021', '2-29', '1 September 2022'),
    ('The Majority Act, 1875', '34/2019', '59', '31 October 2019'),
    (_MOTOR, '18/2023', '26', '13 January 2025'),
    (_MOTOR, '8/2026', '51', '15 August 2026'),
    ('The Real Estate (Regulation and Development) Act, 2016', '8/2026', '70', '7 May 2026'),
    ('The Registration Act, 1908', '34/2019', '90', '31 October 2019'),
    ('The Right to Information Act, 2005', '22/2023', '44', 'November 2025'),
    ('The Special Marriage Act, 1954', '6/2019', '4', '1 March 2019'),
    (_TRADE_MARKS, '33/2021', '21', '4 April 2021'),
    (_TRADE_MARKS, '18/2023', '30', '1 August 2024'),
]]

# Parts of those sections that are left out: not in force yet, or about something the library lacks.
LEFT_OUT = {
    ('22/2023', 44): ['(1)', '(2)'],        # the telecom regulator's Act; the Information Technology Act, not in force
    ('37/2025', 1908): ['(ii)'],            # the Orders at the end of the Civil Procedure Code
    ('4/2026', 84): ['(c)'],                # declarations through a depository, from 1 April 2027
    # creditor-initiated insolvency (section 40), not in force
    ('6/2026', 34): ['(a)(i)', '(a)(ii)'], ('6/2026', 69): ['(b)'], ('6/2026', 70): ['(b)(xx)'],
}

# Instructions amend.py cannot follow as they are printed, in words it can.
IN_OTHER_WORDS = {
    # names a place in the older text that this same section has just reworded
    ('33/2021', 10): 'In section 53A, in sub-section (2), the words “and the decision of the Commercial Court in this behalf shall be final” shall be omitted.',
    # the words are there twice, and it does not say which it means
    ('23/2019', 109): 'In section 105, in sub-section (2), after the words “Appellate Authority”, wherever they occur, the words “or the National Appellate Authority” shall be inserted.',
    # it leaves out an "or" that the Act of 2026 quotes
    ('18/2023', 26): 'In section 192A, in sub-section (1), for the words “six months a fine”, the words “six months or a fine” shall be substituted.',
    ('34/2019', 59): 'In section 1, the words “except the State of Jammu and Kashmir” shall be omitted.',      # "sub-section (2) of section 1": this copy has no numbers there
    ('4/2026', 85): 'In section 394, in sub-section (1), in row 8, in column D, for clauses (a) and (b), the following shall be substituted, namely: “2%”.',      # not the usual words
    ('6/2026', 39): 'Sections 55 to 58 shall be omitted.',                                                     # "Chapter IV of Part II"
}

# Misprints in the Gazette's own text of the amending Acts, one word its page splits in two, three
# places it names in a way amend.py cannot follow, and a table without ruled lines.
MISPRINTS = {'Judical ': 'Judicial ', 'JudiciaI': 'Judicial', 'PrincipaI': 'Principal', 'Technial': 'Technical', 'co ntravention': 'contravention',
             'in the second long line below sub-clause (v), in sub-clause (E)': 'in clause (40), in sub-clause (E)',
             'in the opening portion, for the word “section”, the word “sub-section”': 'for the words “this section”, the words “this sub-section”',
             'in clause (b), in the long line, in sub-clause (c), for item (iv)': 'in clause (c), for sub-clause (iv)',
             'Sl. No. Income Rate, where the Rate, where the promoter is a promoter is other domestic than a domestic company company A B C D '
             '1. Short-term capital gains 2% 10% referred to in section 196 arising from the transfer of such securities. '
             '2. Long-term capital gains 9.5% 17.5% referred to in section 197 or section 198 arising from the transfer of such securities.':
                 '\u2016Sl. No. | Income | Rate, where the promoter is a domestic company | Rate, where the promoter is other than a domestic company\u2016 '
                 '\u2016A | B | C | D\u2016 '
                 '\u20161. | Short-term capital gains referred to in section 196 arising from the transfer of such securities. | 2% | 10%\u2016 '
                 '\u20162. | Long-term capital gains referred to in section 197 or section 198 arising from the transfer of such securities. | 9.5% | 17.5%\u2016'}

# Slips in the older copies, put right so that the words are as the amending Act quotes them.
SLIPS = {
    _MOTOR + '|s.182': ('improsonment for a term', 'imprisonment for term'),
    _MOTOR + '|s.193': ('Whoever engages himself as an agent', '(1) Whoever engages himself as an agent'),
    _GST + '|s.2': ('; \n (ea) Ladakh; and”; ', '; and'),     # the Act of 2020 lists it again, as clause (d)
    _GST + '|s.118': ('National Bench or Regional Benches', 'National Bench or Regional Bench'),
}

# Instructions with nothing to change in the library, by a few of their words: it has no chapter
# headings or Schedules, and leaves out words and sections that were added but never in force.
NOTHING_TO_CHANGE = ['Chapter heading', 'The Eighth Schedule', '“or section 43A”', 'Sections 42, 43 and 43A', 'in sections 74 and 75',
                     'for the word “ensure”',          # the Income-tax Act has the right word already
                     # each of these is done in other words, above
                     'for clauses (a) and (b), the figure and symbol “2%” shall be substituted',
                     'and the decision of the Appellate Board in this behalf', 'after the words “Appellate Authority”, the words “or the National Appellate Authority”',
                     'words, “except the State of Jammu and Kashmir”', 'In Part II of the principal Act, Chapter IV']


def parts(sections):
    """'2-4 34(b)' -> {2: [''], 3: [''], 4: [''], 34: ['(b)']}: the parts wanted of each section ('' is all of it)."""
    wanted = {}
    for token in sections.split():
        first, last, part = re.fullmatch(r'(\d+)(?:-(\d+))?((?:\(\w+\))*)', token).groups()
        for number in range(int(first), int(last or first) + 1):
            wanted.setdefault(number, []).append(part)
    return wanted


def left_out(by, number, item):
    """Is this part, e.g. (a)(ii), of an amending section one of those left out?"""
    return any(item.startswith(part) for part in LEFT_OUT.get((by, number), []))
