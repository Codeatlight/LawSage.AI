"""Where the law text comes from, and which Acts LawSage searches.

The text is not stored in this repository. `python -m services.statutes.build` downloads
one copy of each source into backend/law_data/ and builds the search index there.

- kanoonhq/open-laws (CC0 1.0): the text of India's Central Acts, taken from India Code.
- India Code (indiacode.gov.in): one official PDF each for laws the dataset lacks.
- The Gazette of India (egazette.gov.in): the Income-tax Act, 2025, which India Code does
  not have yet, and the 27 Acts that changed the older ones after that text was made
  (listed in changes.py).
"""
import re

OPEN_LAWS_REVISION = '29c0e8c2b73d6303398f3816338b21709c8f9d37'
OPEN_LAWS_URL = ('https://huggingface.co/datasets/kanoonhq/open-laws/resolve/'
                 f'{OPEN_LAWS_REVISION}/indian_central_acts_complete.jsonl.gz')

_INDIA_CODE = 'https://indiacode.gov.in/server/api/core/bitstreams/{}/content'
OFFICIAL_PDFS = {
    # file name: (title used in answers, India Code bitstream id)
    'bns': ('The Bharatiya Nyaya Sanhita, 2023', '8007a80e-259b-429d-9ca4-1a2f474b5000'),
    'bnss': ('The Bharatiya Nagarik Suraksha Sanhita, 2023', '73f93470-5f6a-4f0f-bc23-1309e32b9554'),
    'bsa': ('The Bharatiya Sakshya Adhiniyam, 2023', 'fa0f7526-d871-41f2-a644-2a42952211f5'),
    'constitution': ('The Constitution of India', '2bd776ff-891e-444c-9344-f63df7b299fc'),
    'limitation': ('The Limitation Act, 1963, Schedule', 'af37573a-01d1-4093-9b71-289aa4a19a82'),
    # The four labour codes, in force from 21 November 2025 (see REPLACED below).
    'wages': ('The Code on Wages, 2019', '7e3863af-0263-4c95-a42a-1bdd0a55a5fc'),
    'industrial-relations': ('The Industrial Relations Code, 2020', '3445e64d-acb1-432d-9684-028ab37cb788'),
    'social-security': ('The Code on Social Security, 2020', '0d5654a4-6119-4ef2-98d5-2a2fecd979dc'),
    'osh': ('The Occupational Safety, Health and Working Conditions Code, 2020', '3a7333e5-1f94-4f64-aff7-be67c0e63435'),
}
OFFICIAL_URLS = {name: _INDIA_CODE.format(bitstream) for name, (_, bitstream) in OFFICIAL_PDFS.items()}
# Headings misprinted in these PDFs (a missing dot, dash or space), so the section would not be found.
MISPRINTS = {
    'bns': [('injury of\nanother person\u2014Whoever', 'injury of\nanother person.\u2014Whoever'),      # s. 217
            ('\n255.\u2014Public servant', '\n255. Public servant')],
    'constitution': [('\uf02a', '')],                                                                # Article 370
    'wages': [('\n39 .Time limit', '\n39. Time limit')],
    'social-security': [('Social Security Organisation, etc. (1)', 'Social Security Organisation, etc.\u2014(1)'),   # s. 9
                        ('\n49.Matters', '\n49. Matters'), ('\n131. other modes', '\n131. Other modes')],
}
# Sections the open-laws copy prints at the end of the one before: {the one before: number}.
SWALLOWED = {'The Dowry Prohibition Act, 1961|s.8': '8A', 'The Negotiable Instruments Act, 1881|s.147': '148'}
# Sections whose printed text is not the law any more: the Supreme Court struck down all or part of
# them, or Parliament changed them after the source was published. The source says so in a
# footnote at best, which can be missing from the section or be cut with the rest of a long
# one, so the note goes before the text.
_JUDGES_CASE = 'on 16 October 2015 (Supreme Court Advocates-on-Record Association v. Union of India)'
_COMMISSION = f'The words about the National Judicial Appointments Commission are not in force: the Supreme Court struck down the amendment that added them {_JUDGES_CASE}. '
_COLLEGIUM = _COMMISSION + 'Judges are appointed and transferred as before it, through the collegium (the Chief Justice of India and the most senior judges).'
_CHIEF_JUSTICE = _COMMISSION + "The Chief Justice makes this request, with the President's consent, as before it."
_TRIBUNALS = ('Clause {} is not in force so far as it shuts out the High Courts: the Supreme Court struck that down on 18 March 1997 (L. Chandra Kumar v. '
              "Union of India). A tribunal's decision can be challenged before a Division Bench of the High Court.")
_COOPERATIVES = ('Part IXB (articles 243ZH to 243ZT) is in force only for multi-State co-operative societies. The Supreme Court held on 20 July 2021 that it '
                 'does not apply to other co-operative societies, which State law governs (Union of India v. Rajendra N. Shah).')
_CONSTITUTION = {
    '31C': 'Only part of this article is in force. It protects laws that give effect to clause (b) or (c) of article 39, not to all of Part IV (Minerva Mills '
           'v. Union of India, 1980), and courts can still ask whether a law really does so (Kesavananda Bharati v. State of Kerala, 1973).',
    **dict.fromkeys(['124', '217', '222', '224'], _COLLEGIUM),
    **dict.fromkeys(['127', '128', '224A'], _CHIEF_JUSTICE),
    **dict.fromkeys(['124A', '124B', '124C'], f'Not in force. The Supreme Court struck down the amendment that added this article {_JUDGES_CASE}.'),
    '231': f'Clause (2)(a), printed as omitted, is in force: the Supreme Court struck down the amendment that omitted it {_JUDGES_CASE}. Under it, the '
           'Governor in article 217 means the Governors of all the States the High Court covers.',
    **dict.fromkeys(['243Z' + letter for letter in 'HIJKLMNOPQRST'], _COOPERATIVES),
    '323A': _TRIBUNALS.format('(2)(d)'),
    '323B': _TRIBUNALS.format('(3)(d)'),
    '368': 'Clauses (4) and (5) are not in force: the Supreme Court declared them invalid on 31 July 1980 (Minerva Mills v. Union of India). Parliament cannot '
           'change the basic structure of the Constitution, and courts can review an amendment.',
    '370': 'No longer operative. From 6 August 2019 all clauses of this article ceased to operate, and all provisions of the Constitution apply to Jammu and '
           'Kashmir (C.O. 273).',
    '371D': 'Clause (5) and its proviso are not in force: the Supreme Court declared them unconstitutional (P. Sambamurthy v. State of Andhra Pradesh, (1987) 1 SCC 362).',
}
# Part III of the Insolvency Code (S.O. 4126(E) of 15 November 2019). Its fresh start process is sections 80 to 93.
_ONLY_GUARANTORS = ("This Part is in force only for people who guaranteed a company's debts (personal guarantors to corporate debtors), since 1 December 2019. "
                    'It has not started for other people or for partnership firms; the older insolvency Acts of 1909 and 1920 still apply to them.')
_FRESH_START = 'This Part has not started as far as the fresh start process goes: nobody can apply for it yet.'
_ALL_OF_INDIA = 'This Act applies in Jammu and Kashmir and in Ladakh too, since 31 October 2019 (S.O. 3912(E)).'
NOTES = {
    **{f'The Constitution of India|Art.{article}': note for article, note in _CONSTITUTION.items()},
    'The Arbitration and Conciliation Act, 1996|s.87':
        'Not in force. The Supreme Court struck down this section on 27 November 2019 (Hindustan Construction Company v. Union of India).',
    'The Central Goods and Services Tax Act, 2017|s.101A':
        'This Authority has not been set up. Since 1 April 2026 the Principal Bench of the GST Appellate Tribunal hears these appeals (S.O. 2286(E) of 7 May 2026).',
    'The Code on Social Security, 2020|s.60':
        'Sub-section (4) covers an adopted child of any age: the Supreme Court struck down the limit of three months on 17 March 2026 (Hamsaanandini Nanduri v. Union of India).',
    'The Consumer Protection Act, 2019|s.1': _ALL_OF_INDIA,
    'The Indian Succession Act, 1925|s.118':
        'Not in force. The Supreme Court struck down this section on 21 July 2003 (John Vallamattom v. Union of India).',
    'The Indian Succession Act, 1925|s.213':
        'No longer law. The Repealing and Amending Act, 2025 removed this section in December 2025, so a will no longer needs probate before a right under it can be claimed in court.',
    'The Information Technology Act, 2000|s.66A':
        'Not in force. The Supreme Court struck down this section on 24 March 2015 (Shreya Singhal v. Union of India) and Parliament removed it from '
        '30 November 2023. Nobody can be prosecuted under it.',
    **{f'The Insolvency and Bankruptcy Code, 2016|s.{n}': _FRESH_START if n in range(80, 94) else _ONLY_GUARANTORS for n in [*range(78, 188), '164A', '183A']},
    'The Protection of Women From Domestic Violence Act, 2005|s.2':
        'Clause (q) is wider than printed: the Supreme Court struck down the words "adult male" and the proviso on 6 October 2016 (Hiral P. Harsora v. Kusum '
        'Narottamdas Harsora), so a complaint can be made against women too.',
    'The Real Estate (Regulation and Development) Act, 2016|s.1': _ALL_OF_INDIA,
    'The Right to Information Act, 2005|s.8':
        'Clause (j) was shortened in November 2025 and now exempts all personal information. It can still be given if the public interest outweighs the harm, '
        'under sub-section (2).',
}

GAZETTE_PDFS = {
    # file name: (title used in answers, Gazette of India URL, number of the last section)
    # As passed on 21 August 2025; in force from 1 April 2026. changes.py lists what has changed since.
    'income-tax-2025': ('The Income-tax Act, 2025', 'https://egazette.gov.in/WriteReadData/2025/265620.pdf', 536),
}

# Acts in the library that newer laws have replaced, and what replaced them. They are left
# out so answers do not rely on repealed law.
REPLACED = {
    'The Industrial Disputes Act, 1947': 'The Industrial Relations Code, 2020 (from 21 November 2025)',
    'The Payment of Gratuity Act, 1972': 'The Code on Social Security, 2020 (from 21 November 2025)',
    'The Maternity Benefit Act, 1961': 'The Code on Social Security, 2020 (from 21 November 2025)',
    "The Employees' Provident Funds and Miscellaneous Provisions Act, 1952": 'The Code on Social Security, 2020',
    'The Income-Tax Act, 1961': 'The Income-tax Act, 2025 (from 1 April 2026, for tax year 2026-27 onwards)',
}

# The Acts ordinary people ask about most. Searching only these keeps the index small
# and stops rarely used Acts from crowding out the right section (tested: 8/10 found
# when searching every Act, 10/10 with this list).
KEY_ACTS = [
    'negotiable instruments act', 'indian contract act', 'limitation act, 1963', 'consumer protection act, 2019',
    'right to information act', 'majority act', 'bharatiya nagarik suraksha sanhita', 'constitution of india',
    'transfer of property act', 'registration act, 1908', 'indian stamp act', 'specific relief act',
    'code of civil procedure', 'arbitration and conciliation act', 'hindu marriage act', 'special marriage act',
    'hindu succession act', 'indian succession act', 'protection of women from domestic violence',
    'dowry prohibition act', 'information technology act, 2000', 'motor vehicles act, 1988', 'sale of goods act',
    'indian partnership act', 'protection of children from sexual offences', 'juvenile justice',
    'maintenance and welfare of parents', 'legal services authorities act', 'sexual harassment of women at workplace',
    'hindu adoptions and maintenance', 'guardians and wards act', 'hindu minority and guardianship',
    'real estate (regulation and development)', 'prevention of corruption act',
    'scheduled castes and the scheduled tribes (prevention of atrocities)', 'insolvency and bankruptcy code',
    'copyright act, 1957', 'trade marks act', 'central goods and services tax act',
]


def is_key_act(title):
    title = re.sub(r"[\u2018\u2019\u201f\u201b`]", "'", title.lower())   # the dataset writes Employees\u201f
    if '(extension of' in title:          # e.g. an Act extending the Civil Procedure Code to Goa
        return False
    return any(name in title for name in KEY_ACTS)


_SMALL = {'and', 'of', 'the', 'to', 'for', 'in', 'on', 'at', 'by'}


def tidy_title(title):
    """'THE INSOLVENCY AND BANKRUPTCY CODE, 2016 LAST UPDATE 01-6-2020' -> 'The Insolvency and Bankruptcy Code, 2016'"""
    title = re.sub(r'\s*\(?last updated?\b.*$', '', title, flags=re.I).strip()
    title = re.sub(r"[\u2018\u2019\u201f\u201b`]", "'", title)
    words = title.title().replace("'S", "'s").split(' ')
    return ' '.join(w.lower() if i and w.lower() in _SMALL else w for i, w in enumerate(words))
