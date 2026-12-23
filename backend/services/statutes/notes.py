"""Facts given to the model together with a section, where the section alone misleads.

A general instruction was not enough. Told that a bounced cheque goes to the magistrate, the
model still sent some people to the police, because the section that says so (142) was not among
the ones found. A note that belongs to section 138 itself is there whenever it is needed. The
others are of three kinds: the text of the Act is not in force or has been overtaken by a
notification; two similar sections are easily taken for each other; or a rule elsewhere decides
the matter. The notes come last in the instructions (services/chat.py): put in front of their
sections, a small model went by the printed text all the same.

Checked in December 2026 against:
- the Acts themselves: Negotiable Instruments Act s. 142; BNSS ss. 58, 174, 187, 222 and First
  Schedule; BNS ss. 63, 67, 318, 319; Motor Vehicles Act ss. 181, 182; Legal Services Authorities Act s. 12
- Consumer Protection (Jurisdiction of the District Commission, the State Commission and the
  National Commission) Rules, 2021, in force since 30 December 2021
- Central Tax notifications 10/2019 (registration) and 14/2019 (composition levy) of 7 March 2019
- BNS s. 106(2): left out when the rest came into force on 1 July 2024 (notification of 23 February 2024)
- Permanent Lok Adalat limit: notification of 20 March 2015
- free legal aid limits: the table on nalsa.gov.in (section 12(h))
"""
import re

from services.fact_check import MONTHS, dates

BNS, BNSS = 'The Bharatiya Nyaya Sanhita, 2023', 'The Bharatiya Nagarik Suraksha Sanhita, 2023'
CONSUMER, GST = 'The Consumer Protection Act, 2019', 'The Central Goods and Services Tax Act, 2017'
LEGAL_AID, PROPERTY = 'The Legal Services Authorities Act, 1987', 'The Transfer of Property Act, 1882'

_CONSUMER = ('Which consumer commission to go to depends on the price paid. By the Rules of 30 December 2021, which replaced the '
             'limits printed in this Act, it is the District Commission up to fifty lakh rupees, the State Commission above that '
             'and up to two crore rupees, and the National Commission above two crore rupees.')
_CUSTODY = ('An arrested person must be taken before a magistrate within twenty-four hours, not counting the journey (section 58 '
            'of the Bharatiya Nagarik Suraksha Sanhita, 2023): the police cannot keep them for fifteen days first. Only the '
            'magistrate can allow longer custody: with the police, up to fifteen days in all.')
_CHEATING = ('When the cheat made the victim hand over money or goods (a seller who takes the payment and never delivers, a '
             'false call from a bank), section 318(4) applies: up to seven years in prison and a fine. Section 318(2), up to '
             'three years, is for other cheating. Section 319, up to five years, is for pretending to be another person. One '
             'act can come under both.')
_HUSBAND = ('A husband cannot be charged with rape of his wife if she is eighteen or older and they live together (section 63, '
            'Exception 2). A challenge to this exception is before the Supreme Court (December 2026). If they live separately, '
            'section 67 applies. A wife who lives with her husband can still complain of cruelty (section 85) and ask for '
            'protection under the Protection of Women from Domestic Violence Act, 2005.')
_GST = ('For someone who supplies only goods, the limit for registration has been forty lakh rupees since 1 April 2019 '
        '(notification 10/2019-Central Tax), not twenty lakh. The forty lakh does not apply to services, to ice cream, pan '
        'masala and tobacco, to those who must register at any turnover (section 24), or in Arunachal Pradesh, Manipur, '
        'Meghalaya, Mizoram, Nagaland, Puducherry, Sikkim, Telangana, Tripura and Uttarakhand.')
_FREE_LAWYER = ('The nine thousand rupees is an old figure. States have raised it, for example to three lakh rupees a year in '
                'Maharashtra and Tamil Nadu, and for cases in the Supreme Court it is five lakh rupees. Women, children and the '
                'others in clauses (a) to (g) qualify whatever they earn. The District Legal Services Authority can tell what '
                'the limit is in a State.')
_RENT = ('Most States have a rent law of their own, which comes before this Act for the homes and shops it covers (in '
         'Maharashtra, the Maharashtra Rent Control Act, 1999). It decides when a tenant can be made to leave and how far '
         'the rent can rise, so the State matters.')

NOTES = {
    'The Negotiable Instruments Act, 1881|s.138':
        'To complain about a bounced cheque, the payee files a written complaint in the court of a magistrate, within one '
        'month after the fifteen days to pay have run out (section 142). It is a criminal case that the payee starts, not the '
        'police: there is no FIR.',
    f'{BNS}|s.356':
        'To complain about defamation, the person defamed files a complaint with a magistrate (section 222 of the Bharatiya '
        'Nagarik Suraksha Sanhita, 2023). It is a non-cognizable offence: the police cannot register an FIR for it.',
    f'{BNS}|s.351':
        'If anyone is in danger, call 112. Report a threat at the police station: the police must write it down. In the central '
        "law it is a non-cognizable offence, so they then need a magistrate's order to investigate it (section 174 of the "
        'Bharatiya Nagarik Suraksha Sanhita, 2023).',
    f'{BNS}|s.106':
        'Sub-section (2), with up to ten years for a driver who flees, is NOT in force: it was left out when this law began on '
        '1 July 2024 and has not been started since (December 2026). A driver who causes a death and flees is punished under '
        'sub-section (1), with up to five years.',
    'The Motor Vehicles Act, 1988|s.182':
        'This section is for someone who has been disqualified from holding a licence. Driving with no licence at all is '
        'punished under section 181: up to three months in prison, or a fine of five thousand rupees, or both.',
    f'{GST}|s.10':
        'The limit has been one crore and fifty lakh rupees since 1 April 2019 (notification 14/2019-Central Tax), not fifty '
        'lakh. It is seventy-five lakh rupees in Arunachal Pradesh, Manipur, Meghalaya, Mizoram, Nagaland, Sikkim, Tripura '
        'and Uttarakhand.',
    f'{LEGAL_AID}|s.22C':
        'The limit has been one crore rupees since 20 March 2015, not ten lakh.',
    **{f'{CONSUMER}|s.{n}': _CONSUMER for n in ('34', '35', '47', '58')},
    **{f'{BNSS}|s.{n}': _CUSTODY for n in ('57', '58', '187')}, 'The Constitution of India|Art.22': _CUSTODY,
    **{f'{BNS}|s.{n}': _CHEATING for n in ('318', '319')},
    **{f'{BNS}|s.{n}': _HUSBAND for n in ('63', '67')},
    **{f'{GST}|s.{n}': _GST for n in ('22', '23')},
    **{f'{LEGAL_AID}|s.{n}': _FREE_LAWYER for n in ('12', '13')},
    **{f'{PROPERTY}|s.{n}': _RENT for n in ('106', '111', '114', '116')},
}


# A crime is punished under the law of its day (BNS s. 358), and LawSage only has today's.
_OLD_CRIME = ('The question mentions {when}. If the crime was committed before 1 July 2024, it is punished under the Indian Penal '
              'Code, 1860, not under the Bharatiya Nyaya Sanhita, 2023: in that case say so first, and say that this section is '
              'the law that replaced the old one. LawSage does not have the text of the old Code.')
_NEW_CODE = (2024, 7, 1)
_MONTH_OR_YEAR = re.compile(r'\b(?:(?P<month>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,? (?:of )?'
                            r'|(?:in|since|during|from|until|till|before|after|around|about|year) (?:the year )?)'
                            r'(?P<year>(?:19|20)\d\d)\b(?! ?(?:rupees|rs\b|/-|people|sq|km|units))', re.I)


def _before_the_new_code(question):
    """The date in a question that is before 1 July 2024, such as 'March 2023', or None. The year of
    an Act ('Dowry Prohibition Act, 1961') is not the date of a crime."""
    for (day, month, year), words in dates(question):
        if (year, month, day) < _NEW_CODE:
            return words
    for m in _MONTH_OR_YEAR.finditer(question):
        month = MONTHS.index(m['month'].lower()) + 1 if m['month'] else 12
        if (int(m['year']), month, 1) < _NEW_CODE:
            return m[0].split(' ')[-1] if not m['month'] else m[0]
    return None


def with_notes(sections, question=''):
    """The sections found, with a 'note' for those that need one. A note that belongs to several of
    them is given once, with the best match."""
    given, out = set(), []
    when = _before_the_new_code(question)
    for section in sections:
        notes = [NOTES.get(section['key'])]
        if when and section['key'].startswith(BNS):
            notes.append(_OLD_CRIME.format(when=when))
        notes = [note for note in notes if note and note not in given]
        given.update(notes)
        out.append({**section, 'note': ' '.join(notes)} if notes else section)
    return out


def with_note_in_text(sections):
    """The sections with their notes as part of the text, for the checks: what a note says is known too."""
    return [{**s, 'text': s['note'] + '\n' + s['text']} if s.get('note') else s for s in sections]
