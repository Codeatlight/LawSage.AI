import os

from PIL import Image, ImageDraw
import pytest

from conftest import SAMPLES
from services.document_processing.pdf_extractor import extract_pdf_text, table_converter


def test_reads_every_page_in_order():
    text = extract_pdf_text(os.path.join(SAMPLES, '05_high_court_judgment.pdf'))
    assert 'Page 1 of 4' in text and 'Page 4 of 4' in text
    assert text.index('Page 1 of 4') < text.index('Page 4 of 4')


def test_page_breaks_are_marked_for_the_summary_page():
    # The summary page splits the text on form feeds to show it page by page.
    pages = extract_pdf_text(os.path.join(SAMPLES, '05_high_court_judgment.pdf')).split('\f')
    assert len(pages) == 4
    assert 'Page 1 of 4' in pages[0] and 'Page 4 of 4' in pages[3]


def test_a_pdf_with_a_picture_does_not_crash(tmp_path):
    # A scanned page: the whole page is one image. Without Tesseract installed the
    # picture is skipped; with it, its text is read. Either way nothing crashes.
    image = Image.new('RGB', (1200, 400), 'white')
    ImageDraw.Draw(image).text((50, 150), 'SCANNED NOTICE 2025', fill='black')
    path = tmp_path / 'scan.pdf'
    image.save(path, 'PDF', resolution=150)
    assert isinstance(extract_pdf_text(str(path)), str)


def page_of(path, blocks):
    """Write a one-page PDF with blocks of lines at (x, y), measured from the bottom left."""
    text = ' '.join(f'BT /F1 11 Tf {x} {y} Td 14 TL ' + ' '.join(f"({line}) '" for line in lines) + ' ET' for x, y, lines in blocks).encode()
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [5 0 R] /Count 1 >>',
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>', b'<< /Length %d >>\nstream\n%s\nendstream' % (len(text), text),
               b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>']
    out, starts = b'%PDF-1.4\n', []
    for number, body in enumerate(objects, 1):
        starts.append(len(out))
        out += b'%d 0 obj\n%s\nendobj\n' % (number, body)
    table = b'xref\n0 6\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % start for start in starts)
    path.write_bytes(out + table + b'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF' % len(out))
    return ' '.join(extract_pdf_text(str(path)).split())


def test_two_columns_are_read_one_after_the_other(tmp_path):
    left = [(60, 740, ['1. The Buyer shall pay Rs 50,000', 'as an advance on signing.']), (60, 680, ['2. The balance is due within', '30 days of delivery.'])]
    right = [(320, 740, ['3. The Seller shall deliver the', 'machine by 1 March 2027.']), (320, 680, ['4. If the Seller is late, it pays', 'Rs 1,000 for each day.'])]
    heading = (150, 800, ['AGREEMENT FOR THE SALE OF ONE USED MACHINE'])
    end = (60, 600, ['This page is signed by both parties at Pune on 1 February 2027 before two witnesses.'])
    text = page_of(tmp_path / 'columns.pdf', [heading, *left, *right, end])
    places = [text.index(start) for start in ('AGREEMENT', '1. ', '2. ', '3. ', '4. ', 'This page')]
    assert places == sorted(places)


def test_the_answers_of_a_form_stay_beside_their_labels(tmp_path):
    text = page_of(tmp_path / 'form.pdf', [(60, 760, ['Name']), (320, 760, ['Asha Kulkarni']), (60, 700, ['Address']),
                                           (320, 700, ['14, Karve Road, Kothrud,', 'Pune 411038']), (60, 640, ['Loan amount']), (320, 640, ['Rs 5,00,000'])])
    assert text == 'Name Asha Kulkarni Address 14, Karve Road, Kothrud, Pune 411038 Loan amount Rs 5,00,000'


def test_table_rows_become_pipe_separated_lines():
    assert table_converter([['Rent', '25,000'], ['Deposit', None]]) == '|Rent|25,000|\n|Deposit|None|'
