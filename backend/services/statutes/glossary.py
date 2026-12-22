"""Everyday words mapped to the words the Acts use.

People ask "is a WhatsApp chat valid proof?" but the Act says "electronic record"; they ask
about a "rent agreement" but the Act says "lease". Keyword search cannot match words that are
not there, and the small embedding model often misses these too. `expand()` adds the legal
terms to the question before searching. The user's question itself is not changed.

Keep each entry general (a way people often say something), not tied to one test question.
"""
import re

EVERYDAY = [
    # Crimes and punishments
    (r'\bjail|\bprison|\bsentence', 'imprisonment'),
    (r'\b(hit|beat|beaten|slapped|punched|attacked|assaulted)\b', 'voluntarily causing hurt'),
    (r'\bbadly (hurt|injured)|\bfracture|broken (bone|arm|leg)', 'grievous hurt'),
    (r'\bbroke into|\bbreak into|\bburglar', 'house-breaking house-trespass theft in dwelling house'),
    (r'\bsnatch|\bgrabbed', 'snatching'),
    (r'\b(stole|steal|stolen|stealing)\b', 'theft'),
    (r'\b(cheated|scam|scammed|duped|conned|fraudster)\b', 'cheating dishonestly induces delivery of property'),
    (r'\bblackmail|unless i pay|demand\w* money', 'extortion'),
    (r'\bthreat', 'criminal intimidation'),
    (r'\bmarried (another|again|someone else)|second (wife|husband|marriage)', 'marries again during the lifetime of husband or wife'),
    (r'\b(fake|forged|false) (document|id|certificate|signature)', 'forgery false document'),
    (r'\bbribe', 'undue advantage public servant'),
    (r'\bhack', 'access computer system without permission'),
    # Police and courts
    (r'\bjudge\b', 'Magistrate'),
    (r'\bbail before|before (the |my )?arrest|fear\w* (i|he|she) will be arrested|anticipatory', 'anticipatory bail apprehension of arrest'),
    (r'\bpolice (station )?(refuse|will not|won\'t|did not)', 'officer in charge of police station information cognizable offence'),
    (r'\bcharge ?sheet', 'police report on completion of investigation'),
    # Evidence
    (r'\bwhatsapp|\bscreenshot|\bcctv|\bprintout|\bemails?\b|\bsms\b|\btext messages?|\b(audio|video|call) recording',
     'electronic record'),
    (r'\baccepted (as|in) evidence|\bvalid (as )?(proof|evidence)|\badmissible|\bcount as (proof|evidence)', 'admissibility'),
    # Family
    (r'\bcome back|live with me|return to (me|the house|home)', 'restitution of conjugal rights'),
    (r'\bwithout (a |any )?will|\bno will\b', 'intestate succession'),
    (r'\b(left me|walked out|deserted)\b', 'desertion'),
    (r'\bmonthly (money|amount|allowance)|money to live on|living expenses|\balimony', 'maintenance'),
    # Property and tenancy
    (r'\brent(al)? agreement|\btenan|\blandlord', 'lease lessor lessee'),
    (r'\b(threw|thrown|kicked|forced) (me |us |them )?out\b|\bforcibly evicted', 'dispossessed of immovable property'),
    (r'\boccup\w+ my (land|plot|house|property)|\bsquat', 'possession adverse'),
    (r'\bbacked out|refus\w* to (complete|sell|transfer|register)|complete the (sale|deal)',
     'specific performance of a contract'),
    (r'\b(need|needs|have|has|must) to be registered|\bcompulsory registration', 'registration compulsory'),
    # Contracts and work
    (r'\bcompetitor|\brival (company|firm)|\bnon-?compete', 'agreement in restraint of trade'),
    (r'\b(1[0-7]|[1-9])[ -](year|yr)s?[ -]old\b|\bunderage', 'minor'),
    (r'\b(minor|underage|(1[0-7]|[1-9])[ -](year|yr)s?[ -]old)\b.*\b(contract|agreement|signed)\b'
     r'|\b(contract|agreement|signed)\b.*\b(minor|underage|(1[0-7]|[1-9])[ -](year|yr)s?[ -]old)\b',
     'competent to contract age of majority'),
    (r'\blied\b|\bfalse promise|\bmisled', 'fraud misrepresentation'),
    (r'\bthreatened into|\bforced (me |him |her )?(to sign|into signing)', 'coercion'),
    (r'\bsalary|\bpay ?cheque|\bpay ?check', 'wages'),
    (r'\b(fired|sacked|laid off|let go)\b', 'termination of service retrenchment'),
    (r'\bpf\b|\bprovident fund', "employees' provident fund"),
    # Tax and loans
    (r'\btds\b', 'income-tax to be deducted at source'),
    (r'\btcs\b', 'collection of tax at source'),
    (r'\bitr\b|\btax returns?\b', 'return of income'),
    (r'\bhra\b|\bhouse rent allowance', 'deductions in respect of rents paid'),
    (r'\bcrypto|\bbitcoin', 'tax on certain incomes transfer of virtual digital asset'),
    (r'\bgift\w*\b.*\btax|\btax\w*\b.*\bgift', 'income from other sources sum of money received without consideration'),
    (r'\b(sell|selling|sold|sale)\b.*(?<!property )(?<!house )\btax|(?<!property )(?<!house )\btax\w*\b.*\b(sell|selling|sold|sale)\b',
     'capital gains transfer of capital asset'),
    (r'\bguarantor|\bstood guarantee', 'liability of surety co-extensive with principal debtor'),
    # Rights and help
    (r'\bcopied my|\bcopies of my|\bpirated', 'copyright infringed'),
    (r'\b(government|state) (take|took|takes|acquire)\w*', 'deprived of property save by authority of law'),
    (r'\bfree lawyer|afford a lawyer|\bfree legal', 'legal services entitlement'),
    (r'\bwrit\b', 'power of High Courts to issue writs'),
]
_RULES = [(re.compile(pattern, re.I), terms) for pattern, terms in EVERYDAY]


def expand(question):
    """The question plus the legal terms for any everyday words in it."""
    extra = [terms for pattern, terms in _RULES if pattern.search(question)]
    return question + ('\n' + '; '.join(extra) if extra else '')
