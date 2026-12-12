import logging

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer, LTChar, LTFigure
import pdfplumber
import pytesseract

# Function to extract text from inline text element
def text_extraction(element):
    line_text = element.get_text()
    line_formats = []
    for text_line in element:
        if isinstance(text_line, LTTextContainer):
            for character in text_line:
                if isinstance(character, LTChar):
                    line_formats.append(character.fontname)
                    line_formats.append(character.size)
    format_per_line = list(set(line_formats))
    return (line_text, format_per_line)

# Function to convert table data into a string format
def table_converter(table):
    table_string = ''
    for row in table:
        cleaned_row = [item.replace('\n', ' ') if item is not None and '\n' in item else 'None' if item is None else item for item in row]
        table_string += '|' + '|'.join(cleaned_row) + '|\n'
    table_string = table_string[:-1]
    return table_string

# Check if element is inside any tables on the page
def is_element_inside_any_table(element, page, tables):
    x0, y0up, x1, y1up = element.bbox
    y0 = page.bbox[3] - y1up
    y1 = page.bbox[3] - y0up
    for table in tables:
        tx0, ty0, tx1, ty1 = table.bbox
        if tx0 <= x0 <= x1 <= tx1 and ty0 <= y0 <= y1 <= ty1:
            return True
    return False

# Find the table for a given element
def find_table_for_element(element, page, tables):
    x0, y0up, x1, y1up = element.bbox
    y0 = page.bbox[3] - y1up
    y1 = page.bbox[3] - y0up
    for i, table in enumerate(tables):
        tx0, ty0, tx1, ty1 = table.bbox
        if tx0 <= x0 <= x1 <= tx1 and ty0 <= y0 <= y1 <= ty1:
            return i
    return None

# Function to read text from a picture inside the PDF with Tesseract OCR
def figure_to_text(element, plumber_page):
    """Render the figure's area of the page as an image and OCR it.

    pdfminer measures from the bottom of the page and pdfplumber from the top,
    so the box is flipped. Returns '' when Tesseract isn't installed or the area is empty."""
    height = plumber_page.height
    box = (max(element.x0, 0), max(height - element.y1, 0),
           min(element.x1, plumber_page.width), min(height - element.y0, height))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return ''
    try:
        image = plumber_page.crop(box).to_image(resolution=300).original
        return pytesseract.image_to_string(image)
    except pytesseract.TesseractNotFoundError:
        logging.warning('Tesseract OCR is not installed; skipping text inside images.')
    except Exception as error:  # a bad image shouldn't stop the rest of the document
        logging.warning('Could not OCR an image in the PDF: %s', error)
    return ''

# Main function to extract text from an uploaded PDF file
def extract_pdf_text(pdf_file):
    """Return the text of every page in order: running text, tables (as | rows |) and OCR of images."""
    pages = []
    with pdfplumber.open(pdf_file) as pdf:
        for pagenum, page in enumerate(extract_pages(pdf_file)):
            plumber_page = pdf.pages[pagenum]
            tables = plumber_page.find_tables()
            table_texts = [table_converter(table.extract()) for table in tables]
            next_table = 0 if tables else -1
            page_content = []

            page_elements = sorted(page._objs, key=lambda element: element.y1, reverse=True)
            for element in page_elements:
                if next_table != -1 and is_element_inside_any_table(element, page, tables):
                    table_found = find_table_for_element(element, page, tables)
                    if table_found == next_table:
                        page_content.append(table_texts[next_table])
                        next_table = next_table + 1 if next_table + 1 < len(tables) else -1
                    continue
                if isinstance(element, LTTextContainer):
                    page_content.append(text_extraction(element)[0])
                elif isinstance(element, LTFigure):
                    page_content.append(figure_to_text(element, plumber_page))

            pages.append(''.join(page_content))
    # A form feed marks each page break, so the summary page can show the text page by page.
    return '\n\f'.join(pages)
