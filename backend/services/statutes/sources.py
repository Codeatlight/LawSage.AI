"""Where the law text comes from, and which Acts LawSage searches.

The text is not stored in this repository. `python -m services.statutes.build` downloads
one copy of each source into backend/law_data/ and builds the search index there.

- kanoonhq/open-laws (CC0 1.0): the text of India's Central Acts, taken from India Code.
- India Code (indiacode.gov.in): one official PDF each for laws the dataset lacks.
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
}
OFFICIAL_URLS = {name: _INDIA_CODE.format(bitstream) for name, (_, bitstream) in OFFICIAL_PDFS.items()}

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
    'real estate (regulation and development)', 'prevention of corruption act', 'payment of gratuity act',
    'industrial disputes act', "employees' provident funds", 'maternity benefit act',
    'scheduled castes and the scheduled tribes (prevention of atrocities)', 'insolvency and bankruptcy code',
    'copyright act, 1957', 'trade marks act', 'income-tax act, 1961', 'central goods and services tax act',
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
