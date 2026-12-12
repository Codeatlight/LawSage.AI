import os

from PIL import Image, ImageDraw
import pytest

from conftest import SAMPLES
from services.document_processing.pdf_extractor import extract_pdf_text, table_converter


def test_reads_every_page_in_order():
    text = extract_pdf_text(os.path.join(SAMPLES, '05_high_court_judgment.pdf'))
    assert 'Page 1 of 4' in text and 'Page 4 of 4' in text
    assert text.index('Page 1 of 4') < text.index('Page 4 of 4')


def test_a_pdf_with_a_picture_does_not_crash(tmp_path):
    # A scanned page: the whole page is one image. Without Tesseract installed the
    # picture is skipped; with it, its text is read. Either way nothing crashes.
    image = Image.new('RGB', (1200, 400), 'white')
    ImageDraw.Draw(image).text((50, 150), 'SCANNED NOTICE 2025', fill='black')
    path = tmp_path / 'scan.pdf'
    image.save(path, 'PDF', resolution=150)
    assert isinstance(extract_pdf_text(str(path)), str)


def test_table_rows_become_pipe_separated_lines():
    assert table_converter([['Rent', '25,000'], ['Deposit', None]]) == '|Rent|25,000|\n|Deposit|None|'
