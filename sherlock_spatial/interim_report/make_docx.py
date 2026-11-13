"""interim_report.tex -> interim_report.docx (editable). Citations become numbers, figures use the PNG versions, the section macro becomes a heading, the bibliography becomes plain paragraphs.
Usage: python3 make_docx.py   (needs pandoc and python-docx)"""
import re, subprocess
from docx import Document
from docx.shared import Pt, Inches
s = open("interim_report.tex").read()
keys = re.findall(r"\\bibitem\{(\w+)\}", s); num = {k: i + 1 for i, k in enumerate(keys)}
body, bib = s.split(r"\begin{thebibliography}{9}"); bib = bib.split(r"\end{thebibliography}")[0]
body = re.sub(r"~?\\cite\{([\w,]+)\}", lambda m: " [" + ",".join(str(num[k]) for k in m.group(1).split(",")) + "]", body)
body = re.sub(r"\\hd\{([^}]*)\}", r"\n\\section*{\1}\n", body)
body = re.sub(r"\\newcommand\{\\hd\}\[1\]\{[^\n]*\n", "", body)
body = body.replace(r"\includegraphics[width=0.7\textwidth]{figures/fig_eda.pdf}", r"\includegraphics[width=5.4in]{figures/fig_eda.png}").replace(r"\includegraphics[width=0.64\textwidth]{figures/fig_results.pdf}", r"\includegraphics[width=5.2in]{figures/fig_results.png}")
body = body.replace(r"$\pm$", "±").replace(r"$-$", "−").replace("$r$", r"\emph{r}").replace("~", " ").replace(r"\quad", "   ")
assert "$" not in body, re.findall(r".{20}\$.{20}", body)
head, b = body.split(r"\begin{document}", 1)
b = re.sub(r"\\begin\{center\}\s*\{\\large\\bfseries ([^}]*)\}\\\\\[3pt\]\s*([^\n]*)\n\\end\{center\}", r"\\begin{center}\\textbf{\1}\\\\ \2\\end{center}", b, count=1)
items = [re.sub(r"\\url\{([^}]*)\}", r"\1", x.strip()) for x in bib.split(r"\bibitem")[1:]]; items = [re.sub(r"^\{\w+\}\s*", "", x) for x in items]
refs = "\\section*{References}\n" + "\n\n".join(f"[{i + 1}] {x}" for i, x in enumerate(items)) + "\n"
b = b.replace(r"\end{document}", "") + refs
open("interim_report_docx.tex", "w").write("\\documentclass{article}\\usepackage{graphicx}\\usepackage{booktabs}\\begin{document}" + b + "\\end{document}\n")
subprocess.run(["pandoc", "interim_report_docx.tex", "-f", "latex", "-t", "docx", "-o", "interim_report_raw.docx", "--resource-path=."], check=True)
d = Document("interim_report_raw.docx")
for sec in d.sections: sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(0.9)
for st in d.styles:
    try: st.font.name = "Times New Roman"
    except Exception: pass
for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    try: st = d.styles[n]; st.font.size = Pt(10.5); st.paragraph_format.space_after = Pt(4); st.paragraph_format.space_before = Pt(0)
    except KeyError: pass
for t in d.tables:
    if "Table Grid" in [x.name for x in d.styles]: t.style = d.styles["Table Grid"]
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9)
d.save("interim_report.docx"); print("saved interim_report.docx")
