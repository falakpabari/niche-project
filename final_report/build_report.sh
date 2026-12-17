#!/bin/bash
# Build the report PDF and Word file from FINAL_REPORT.md (needs pandoc, LibreOffice and python-docx). Usage: bash final_report/build_report.sh
set -e
cd "$(dirname "$0")"
pandoc FINAL_REPORT.md --resource-path=. -o FINAL_REPORT.docx
python3 style_docx.py FINAL_REPORT.docx
soffice --headless --convert-to pdf FINAL_REPORT.docx >/dev/null
echo "built FINAL_REPORT.docx and FINAL_REPORT.pdf"
