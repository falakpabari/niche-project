"""Apply the report formatting (Times New Roman, 1 inch margins, fixed table columns, figure width) to a pandoc .docx."""
import sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SIZES = {"Normal": (11, None), "Body Text": (11, None), "First Paragraph": (11, None), "Compact": (10, None), "Title": (16, True),
         "Author": (11, None), "Heading 2": (12.5, True), "Image Caption": (10, None), "Table Caption": (10, True), "Captioned Figure": (11, None)}

def set_font(style, size, bold):
    style.font.name = "Times New Roman"; style.font.size = Pt(size)
    if bold is not None: style.font.bold = bold
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(W + "rFonts")
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for k in ("ascii", "hAnsi", "cs", "eastAsia"): rf.set(W + k, "Times New Roman")

doc = Document(sys.argv[1])
for sec in doc.sections: sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
for name, (size, bold) in SIZES.items():
    if name in [s.name for s in doc.styles]: set_font(doc.styles[name], size, bold)
for name in ("Title", "Author", "Heading 2"):
    if name in [s.name for s in doc.styles]: doc.styles[name].font.color.rgb = RGBColor(0, 0, 0)
for p in doc.paragraphs:
    p.paragraph_format.space_after = Pt(5); p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.space_before = Pt(8) if p.style.name.startswith("Heading") else Pt(0)
    if p.style.name in ("Body Text", "First Paragraph"): p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for t in doc.tables:
    t.autofit = False; n = len(t.columns); first = Inches(2.9) if n >= 4 else Inches(2.4); rest = int((Inches(6.5) - first) / (n - 1))
    for i, gc in enumerate(t._tbl.find(W + "tblGrid").findall(W + "gridCol")): gc.set(W + "w", str(int((first if i == 0 else rest) / 635)))
    layout = OxmlElement("w:tblLayout"); layout.set(W + "type", "fixed"); t._tbl.tblPr.append(layout)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = first if i == 0 else rest
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                for run in p.runs: run.font.size = Pt(9.5); run.font.name = "Times New Roman"
for shape in doc.inline_shapes:
    ratio = shape.height / shape.width; shape.width = Inches(6.3); shape.height = int(Inches(6.3) * ratio)
doc.save(sys.argv[1])
