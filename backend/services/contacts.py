"""Web addresses and helplines in answers: only the official ones below are shown.

A language model can write an address or a number that looks official and does not exist: one
answer sent people to a made-up consumer portal, and another gave two helplines that are not
real. Every site here was opened on 23 December 2026, and every number but 100 (the police, known
to everyone) was checked that day on a government site: 112.gov.in, ncw.gov.in, depwd.gov.in,
consumerhelpline.gov.in or nalsa.gov.in.
"""
import re

# The ones people need most: the model is told about these.
SUGGESTED_SITES = {
    'cybercrime.gov.in': 'online fraud',
    'e-jagriti.gov.in': 'consumer complaints',
    'nalsa.gov.in': 'free legal aid',
    'rtionline.gov.in': 'RTI to central government offices',
    'shebox.wcd.gov.in': 'sexual harassment at work',
    'ecourts.gov.in': 'the status of a court case',
    'judgments.ecourts.gov.in': 'court judgments',
}
OFFICIAL_SITES = [*SUGGESTED_SITES, 'consumerhelpline.gov.in', 'samadhan.labour.gov.in', 'pgportal.gov.in', 'incometax.gov.in',
                  'gst.gov.in', 'epfo.gov.in', 'parivahan.gov.in', 'indiacode.gov.in', 'ncw.gov.in']
HELPLINES = {
    '112': 'any emergency',
    '1930': 'online fraud',
    '181': 'women',
    '1098': 'children',
    '14567': 'senior citizens',
    '1915': 'consumer complaints',
    '15100': 'free legal aid',
}
# Right too, but not suggested: police, National Commission for Women, consumers, mental health, unorganised workers.
OTHER_HELPLINES = ['100', '14490', '1800114000', '14416', '14434']
REMOVED = '[web address removed: not on LawSage\'s list of official sites]'
REMOVED_NUMBER = '[phone number removed: not on LawSage\'s list of official helplines]'

_HYPHEN = '[-\u2010\u2011]'
_LABEL = rf'[a-z0-9](?:(?:[a-z0-9]|{_HYPHEN})*[a-z0-9])?'
_ADDRESS = re.compile(rf'(?:https?://)?(?:[\w.+-]+@)?((?:{_LABEL}\.)+(?:in|com|org|net|info|gov|edu|co|io))\b(?::\d+)?(?:/[^\s,;<>()\[\]]*)?', re.I)

_GAP = '[ \u00a0\u202f\u2010\u2011-]?'
# 1800-121-9999, 011-2338 5368, 98765 43210. Not part of an amount or of a longer number.
_FULL_NUMBER = re.compile(rf'(?<![\d,.\u20b9])(?<!Rs )(?<!Rs\. )(?:\+?91{_GAP})?(?:1[89]00{_GAP}\d{{2,4}}{_GAP}\d{{3,5}}|0\d{{2,4}}{_GAP}\d{{4}}{_GAP}\d{{3,4}}'
                          rf'|[6-9]\d{{4}}{_GAP}\d{{5}})(?![\d,]\d|\d)')
# A short number counts as a phone number only next to a word for calling: "helpline 1091", "dial 100", "181 (Women Helpline)".
_CALL = r'(?:helplines?|hotline|toll[- ]free|dial|call|ring)'
_SHORT_NUMBER = re.compile(rf'(?P<before>\b{_CALL}(?: (?:numbers?|no\.?|at|on|is|the|police|to))*[ :(\u2013-]*)(?P<number>(?!1[89]00)\d{{3,5}})(?!\d|,\d|{_HYPHEN}\d)'
                           rf'|(?<![\d,.\u20b9])\b(?P<first>\d{{3,5}})(?=[ (\u2013-]+[^\n.;,()\d]{{0,45}}\bhelpline)', re.I)


def is_official(host):
    host = re.sub(_HYPHEN, '-', host.lower())
    return any(host == site or host.endswith('.' + site) for site in OFFICIAL_SITES)


def _without_brackets(text, removed):
    """'the e-Daakhil portal ([web address removed ...])' reads better without the brackets."""
    return re.sub(rf' ?\((?:\*\*)?{re.escape(removed)}(?:\*\*)?\)', '', text)


def only_official(answer, question=''):
    """The answer without the web addresses and phone numbers that are not on the lists. A number
    from the user's own question stays."""
    known = {*HELPLINES, *OTHER_HELPLINES, *re.findall(r'\d{3,}', question), *re.findall(r'\d{3,}', re.sub(_GAP, '', question))}

    def site(m):
        return re.sub(_HYPHEN, '-', m[0]) if is_official(m[1]) else REMOVED

    def number(m):
        parts = m.groupdict()
        digits = re.sub(r'\D', '', parts.get('number') or parts.get('first') or m[0])
        if digits in known or digits[-10:] in known:
            return m[0]
        return (parts.get('before') or '') + REMOVED_NUMBER

    answer = _without_brackets(_ADDRESS.sub(site, answer), REMOVED)
    return _without_brackets(_SHORT_NUMBER.sub(number, _FULL_NUMBER.sub(number, answer)), REMOVED_NUMBER)
