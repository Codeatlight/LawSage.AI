"""The server checks the dates of a summary and the page lists the dates of a document. Both must
read the same ways of writing a date, or the page would warn about dates that are right."""
import json
import os
import shutil
import subprocess

import pytest

from services.fact_check import dates, unsupported_facts

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, '..', 'frontend', 'static', 'js', 'summarization.js')
with open(os.path.join(HERE, 'date_examples.json'), encoding='utf-8') as f:
    EXAMPLES = json.load(f)


def page_functions(call, data):
    """Run one of the page's functions in Node, outside the browser."""
    program = ('global.document = { addEventListener() {} };'
               'const fs = require("fs"); eval(fs.readFileSync(process.argv[1], "utf8") + ";global.call = ' + call + '");'
               'console.log(JSON.stringify(global.call(JSON.parse(fs.readFileSync(0, "utf8")))));')
    out = subprocess.run(['node', '-e', program, SCRIPT], input=json.dumps(data), capture_output=True, text=True,
                         encoding='utf-8', timeout=30, check=True)
    return json.loads(out.stdout)


def test_the_server_reads_every_way_of_writing_a_date():
    for text, expected in EXAMPLES.items():
        assert sorted(f'{y}-{m:02}-{d:02}' for (d, m, y), _ in dates(text)) == expected, text


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js is not installed')
def test_the_page_reads_the_same_dates():
    found = page_functions('(texts) => texts.map((t) => findDates(t).map((d) => d.date.toISOString().slice(0, 10)))', list(EXAMPLES))
    assert dict(zip(EXAMPLES, found)) == EXAMPLES


def test_a_date_written_differently_is_not_flagged():
    for written in ('03.04.25', '3-Apr-2025', '2025-04-03', 'this 3rd day of April, 2025'):
        assert unsupported_facts('The notice is dated 3 April 2025.', f'Notice dated {written} to the tenant.') == []
        assert [i['kind'] for i in unsupported_facts('The notice is dated 4 April 2025.', f'Notice dated {written} to the tenant.')] == ['date']
