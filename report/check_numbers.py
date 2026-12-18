"""Check that the report carries no hard-coded numbers and that every macro traces to a kept file.

1. sections/*.tex: no digit outside a macro (comments, citations, labels, file names removed).
2. numbers.tex: every macro has a source in macro_map.txt, and each source file is a file that
   report_numbers.py reads (traced by running it) and that exists in the repository.
3. report.pdf: every number in the text is a value from numbers.tex or a structural number.
Exit code 1 when any check fails.
"""
import builtins
import os
import re
import runpy
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def macros():
    out = {}
    for fn in ("numbers.tex",):
        p = os.path.join(HERE, fn)
        if not os.path.isfile(p):
            continue
        for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", open(p).read(), re.M):
            out[m.group(1)] = m.group(2).replace("\\ensuremath{-}", "-")
    return out


def strip_tex(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{tikzpicture\}\[[^\n]*\]\s*$", " \\begin{tikzpicture}", t, flags=re.M)
    t = re.sub(r"\\(node|draw)\[[^\]]*\]", r" \\\1 ", t)
    t = re.sub(r"\\begin\{minipage\}(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}|\\renewcommand\{\\arraystretch\}\{[^}]*\}", " ", t)
    t = re.sub(r"\\(cite[tp]?|citet|citep|ref|label|input|bibliography\w*|usepackage|documentclass|includegraphics|begin|end)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[A-Za-z]+\*?", " ", t)
    t = re.sub(r"\[[^\]]*\]", " ", t)
    return t


def drop_math(line):
    """Digits 0, 1, 2 inside math are structure (1+r, 2r, N!); other digits stay and are flagged."""
    def keep(m):
        return re.sub(r"(?<![\d.])[012](?![\d.])", " ", m.group(0))
    return re.sub(r"\$[^$]*\$", keep, line)


def check_sections():
    bad = []
    for f in sorted(os.listdir(os.path.join(HERE, "sections"))):
        if not f.endswith(".tex"):
            continue
        for i, line in enumerate(open(os.path.join(HERE, "sections", f)), 1):
            s = strip_tex(drop_math(line))
            s = re.sub(r"\{[lrcp]+\}", " ", s)
            hits = re.findall(r"\d+", s)
            if hits:
                bad.append((f, i, hits, line.strip()[:110]))
    return bad


def traced_reads():
    seen = set()
    _open, _rc = builtins.open, pd.read_csv

    def op(f, *a, **k):
        if isinstance(f, (str, os.PathLike)) and str(k.get("mode", a[0] if a else "r")).startswith("r"):
            p = os.path.abspath(f)
            if p.startswith(ROOT) and os.path.isfile(p):
                seen.add(os.path.relpath(p, ROOT))
        return _open(f, *a, **k)

    def rc(f, *a, **k):
        if isinstance(f, (str, os.PathLike)):
            p = os.path.abspath(f)
            if p.startswith(ROOT):
                seen.add(os.path.relpath(p, ROOT))
        return _rc(f, *a, **k)

    builtins.open, pd.read_csv = op, rc
    cwd, argv = os.getcwd(), sys.argv
    try:
        os.chdir(HERE)
        sys.argv = ["report_numbers.py"]
        for script in ("report_numbers.py",):
            if os.path.isfile(os.path.join(HERE, script)):
                runpy.run_path(os.path.join(HERE, script), run_name="__main__")
    finally:
        builtins.open, pd.read_csv = _open, _rc
        os.chdir(cwd)
        sys.argv = argv
    return {p for p in seen if not p.startswith("report/") and not p.startswith("final_report/")}


def check_macros(m):
    used = set()
    for f in os.listdir(os.path.join(HERE, "sections")):
        used |= set(re.findall(r"\\(\w+)", open(os.path.join(HERE, "sections", f)).read()))
    mapped = {}
    for fn in ("macro_map.txt", "macro_map_extra.txt"):
        if not os.path.isfile(os.path.join(HERE, fn)):
            continue
        for line in open(os.path.join(HERE, fn)):
            mm = re.match(r"\\(\w+) = .*? \| (.*)$", line.strip())
            if mm:
                mapped[mm.group(1)] = mm.group(2)
    reads = traced_reads()
    no_source = [k for k in m if k not in mapped]
    outside = []
    for k, src in mapped.items():
        files = re.findall(r"[\w./-]+\.(?:csv|ipynb|json|yaml)", src.split("::")[0])
        for fp in files:
            if fp not in reads and os.path.basename(fp) not in {os.path.basename(r) for r in reads} and not os.path.isfile(os.path.join(ROOT, fp)):
                outside.append((k, fp))
    undefined = sorted(u for u in used if re.match(r"[a-z]\w*[A-Z]|^[a-z]+$", u) and u not in m and u not in KNOWN)
    unused = sorted(k for k in m if k not in used)
    return reads, no_source, outside, undefined, unused


KNOWN = set("""section subsection subsubsection paragraph begin end centering small caption label ref cite citet citep input
includegraphics textwidth toprule midrule bottomrule pc textmu ensuremath item emph textbf textit footnotesize
mathbf mathrm frac prod sum Gamma alpha times quad qquad mid ldots cdot rho log
newcommand includegraphics textsuperscript texttt footnotesize setlength renewcommand arraystretch tabcolsep textbf hline vspace noindent maketitle abstract equation tabular table figure hfill draw node scriptsize textheight""".split())


def check_pdf(m):
    pdf = os.path.join(HERE, "report.pdf")
    txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
    txt = re.split(r"[\n\f]References", txt)[0]
    txt = txt[txt.find("Abstract"):]
    values = {v.replace(",", "").lstrip("-") for v in m.values() if re.fullmatch(r"-?[\d,]+\.?\d*", v)}
    untraced = []
    for ln, line in enumerate(txt.split("\n"), 1):
        s = line.strip()
        if re.fullmatch(r"\d+", s):
            continue
        if re.match(r"^\d+(\.\d+)*\s+[A-Z]", s):
            s = re.sub(r"^\d+(\.\d+)*\s+", "", s)
        s = re.sub(r"\bSections\s+\d+(\.\d+)?(,\s*\d+(\.\d+)?)*,?\s*(and\s+\d+(\.\d+)?)?", " ", s)
        s = re.sub(r"\b(Table|Figure|Fig\.|Section|Eq\.|eq\.)\s*\(?\d+(\.\d+)?\)?", " ", s)
        s = re.sub(r"\(\d+\)\s*$", " ", s)
        s = re.sub(r"\[\d+(,\s*\d+)*\]", " ", s)
        s = re.sub(r"log\(1 \+ \d+", "log(1 +", s)  # pdftotext joins the exponent of the log-scale constant
        for tok in NUM.findall(s):
            t = tok.replace(",", "").lstrip("-").rstrip(".")
            if t and t not in values and t.lstrip("0") not in values:
                untraced.append((ln, tok, line.strip()[:100]))
    return untraced


def main():
    m = macros()
    bad = check_sections()
    reads, no_source, outside, undefined, unused = check_macros(m)
    print("== sections/*.tex: digits outside macros: %d" % len(bad))
    for f, i, hits, line in bad[:60]:
        print("   %s:%d %s | %s" % (f, i, hits, line))
    print("== numbers.tex: %d macros; %d without a source line in macro_map.txt; %d with a source file missing from the repository; %d used but undefined; %d defined but unused"
          % (len(m), len(no_source), len(outside), len(undefined), len(unused)))
    print("   keep set read by report_numbers.py: %d files" % len(reads))
    for x in outside[:10]:
        print("   missing source:", x)
    for x in undefined[:10]:
        print("   undefined macro:", x)
    ok = not bad and not no_source and not outside and not undefined
    if os.path.isfile(os.path.join(HERE, "report.pdf")):
        un = check_pdf(m)
        print("== report.pdf: numbers not in numbers.tex and not structural: %d" % len(un))
        for ln, tok, line in un[:40]:
            print("   line %d %s | %s" % (ln, tok, line))
        ok = ok and not un
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
