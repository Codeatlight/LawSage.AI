# Sample legal documents

Fictional legal documents (Indian context) for testing LawSage.AI's upload → summarize flow.
All parties, courts and case numbers are made up. They are not real documents and not legal advice.

| File | Type | Pages | What a good summary should mention |
|------|------|-------|------------------------------------|
| `01_mutual_nda.pdf` | Mutual NDA | 2 | 2-year term, 3-year survival, exclusions, arbitration seated in Bengaluru |
| `02_rent_agreement.pdf` | Residential rent agreement | 2 | 11 months, Rs. 18,000 rent, Rs. 36,000 deposit, 3-month lock-in, 1-month notice |
| `03_employment_agreement.pdf` | Employment agreement | 3 | Rs. 9.6 lakh CTC, 6-month probation, IP assignment, 60-day notice, non-solicitation |
| `04_legal_notice_cheque_dishonour.pdf` | Sec. 138 NI Act legal notice | 2 | Rs. 2,45,000 cheque bounced, 15-day payment demand, threat of criminal case |
| `05_high_court_judgment.pdf` | High Court appeal judgment | 4 | Builder delay, no force majeure, refund + 12% interest upheld, compensation cut to Rs. 50,000 |

The PDFs are text-based (no images), so extraction uses pdfminer/pdfplumber and never needs Tesseract OCR.

## Regenerating

Edit the text in `source/*.txt`, then run (standard library only):

```bash
python sample_documents/make_sample_pdfs.py
```

In the source files, `# Heading` lines become bold headings (the first is the title), and blank lines separate paragraphs.
