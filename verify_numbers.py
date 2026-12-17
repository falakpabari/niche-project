"""Trace every number in the STEP8, STEP9 and STEP10 reports to a cell of a results file, section by section.
A number is TRACED when a numeric cell (value, column mean or group mean) of a results file belonging to its section rounds to it; UNTRACED ones go to results/untraced_step8_10.txt for hand checking.
Usage (repository root): python3 verify_numbers.py -> writes results/FINAL_TABLE.csv and results/untraced_step8_10.txt and prints a summary."""
import re, os, json, glob, itertools
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); REPORTS = {"STEP8": ("experiments/08_supervision", "docs/notes/08_supervision.md"), "STEP9": ("experiments/09_transfer_lopo", "docs/notes/09_transfer_lopo.md"), "STEP10": ("experiments/10_context", "docs/notes/10_context.md")}
ALWAYS = ["experiments/09_transfer_lopo/results_r1_lopo.csv", "experiments/10_context/results_g0b_table.csv", "experiments/10_context/results_step10_summary.csv"]
KEYWORDS = {"neighborhood scale": ["lopo_scales"], "leave-one-patient-out at three": ["lopo_scales"], "baselines": ["baseline"], "audit": ["audit"], "closing": ["step10_summary", "g0d", "g0c", "g1", "g4", "h1", "h2", "h3", "h4"], "rung 3": ["r3"], "rung 2": ["r2", "9_2"], "rung 1": ["9_1"], "diagnostics d1 and d2": ["d1", "d2"]}
def flatten_json(o, prefix = ""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flatten_json(v, prefix + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from flatten_json(v, prefix + "[%d]" % i)
    elif isinstance(o, (int, float)) and not isinstance(o, bool): yield prefix, float(o)
FILES = {}
for d in ["experiments/08_supervision", "experiments/09_transfer_lopo", "experiments/10_context", "results", "notebook_data/patients"]:
    for f in sorted(glob.glob(os.path.join(ROOT, d, "**", "*.csv"), recursive = True) + glob.glob(os.path.join(ROOT, d, "**", "*.json"), recursive = True)):
        rel = os.path.relpath(f, ROOT)
        if "cache" in rel or os.path.getsize(f) > 30e6 or rel.endswith("FINAL_TABLE.csv"): continue
        FILES[rel] = f
CACHE = {}
def file_values(rel, pairs):
    key = (rel, pairs)
    if key in CACHE: return CACHE[key]
    out = []; f = FILES[rel]
    if rel.endswith(".json"):
        try: out = [(v, "%s::%s" % (rel, k)) for k, v in flatten_json(json.load(open(f)))]
        except Exception: pass
    else:
        try: df = pd.read_csv(f, low_memory = False)
        except Exception: df = None
        if df is not None and len(df) <= 300000:
            num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]; cat = [c for c in df.columns if c not in num and df[c].nunique() <= 60]
            for c in num:
                col = df[c].astype(float)
                if len(df) <= 400: out += [(float(v), "%s::%s::row %d" % (rel, c, i)) for i, v in enumerate(col.values) if np.isfinite(v)]
                if len(df) > 1:
                    out += [(float(col.mean()), "%s::%s::mean of all rows" % (rel, c)), (float(col.std()), "%s::%s::sd of all rows" % (rel, c))]
                    for k in ((1, 2) if pairs else (1,)):
                        for cs in itertools.combinations(cat, k):
                            for stat in ("mean", "std"):
                                g = getattr(df.groupby(list(cs))[c], stat)()
                                out += [(float(v), "%s::%s::%s by %s = %s" % (rel, c, stat, "+".join(cs), key_)) for key_, v in g.items() if np.isfinite(v)]
    idx = {}
    for v, src in out:
        if not np.isfinite(v): continue
        for dd in range(0, 5):
            idx.setdefault(("v", dd, f"{v:.{dd}f}"), []).append(src); idx.setdefault(("p", dd, f"{100 * v:.{dd}f}"), []).append(src)
    CACHE[key] = idx; return idx
HEAD_TOKEN = re.compile(r"(?<![\w.])([A-Za-z]\d+[a-z]?|\d\.\d+[a-z]?|\d[a-z])(?![\w])")
def section_files(heading, step):
    toks = [t.lower().replace(".", "_") for t in HEAD_TOKEN.findall(heading)]; files = set()
    for rel in FILES:
        if not rel.startswith(step + "/"): continue
        base = os.path.basename(rel).lower(); base = base[len("results_"):] if base.startswith("results_") else base
        for t in toks:
            if re.match(re.escape(t) + r"(?![a-z0-9])", base): files.add(rel)
    for kw, parts in KEYWORDS.items():
        if kw in heading.lower():
            for rel in FILES:
                if rel.startswith(step + "/") and any(p in os.path.basename(rel).lower() for p in parts): files.add(rel)
    return sorted(files)
TOKEN = re.compile(r"(?<![\w./-])(-?\d+(?:\.\d+)?)(%?)(?![\w./-])|(?<![\w./-])(\d{1,3}(?:,\d{3})+)(?![\w./-])")
def tokens(line):
    for m in TOKEN.finditer(line):
        if m.group(3): yield m.group(0), float(m.group(3).replace(",", "")), 0, False; continue
        s, pct = m.group(1), m.group(2) == "%"; dec = len(s.split(".")[1]) if "." in s else 0; v = float(s)
        if not pct and dec == 0 and abs(v) < 1000: continue
        if not pct and dec == 0 and 1900 <= abs(v) <= 2100: continue
        yield m.group(0), v, dec, pct
def lookup(files, key, pairs):
    hits = []
    for rel in files:
        if rel in FILES: hits += file_values(rel, pairs).get(key, [])
    return hits
def main():
    rows = []
    for rname, (step, path) in REPORTS.items():
        p = os.path.join(ROOT, path)
        if not os.path.exists(p): print("missing", path); continue
        heading = ""; sfiles = []; scope = "global"; gfiles = [r for r in FILES if r.startswith(step + "/")]
        for ln, line in enumerate(open(p).read().split("\n"), 1):
            if line.startswith("#"):
                heading = line.lstrip("# ").strip(); sfiles = section_files(heading, step); scope = "section" if sfiles else "global"; continue
            if line.startswith("```") or line.strip().startswith("|---") or "http" in line or line.startswith("!["): continue
            for tok, v, dec, pct in tokens(line):
                key = ("p" if pct else "v", dec, f"{v:.{dec}f}")
                if scope == "section": cand = lookup(sfiles + ALWAYS + [r for r in FILES if r.endswith("ceiling.json") or r.endswith("type_frequencies_raw.json")], key, True)
                else: cand = lookup(gfiles + ALWAYS + [r for r in FILES if r.endswith("ceiling.json") or r.endswith("type_frequencies_raw.json")], key, False)
                rows.append(dict(report = rname, line = ln, section = heading[:60], token = tok, value = v, precision = dec, percent = pct, scope = scope, status = "traced" if cand else "untraced", n_candidate_sources = len(set(cand)), source = cand[0] if cand else "", other_sources = " ; ".join(list(dict.fromkeys(cand))[1:3]), context = line.strip()[:160]))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(ROOT, "results", "FINAL_TABLE.csv"), index = False)
    with open(os.path.join(ROOT, "results", "untraced_step8_10.txt"), "w") as f:
        for r in T[T.status == "untraced"].itertuples(): f.write("%s line %d [%s]: %s | %s\n" % (r.report, r.line, r.section, r.token, r.context))
    print(T.groupby(["report", "scope", "status"]).size().unstack(fill_value = 0)); print("share traced: %.1f%% (unique source: %.1f%%)" % (100 * (T.status == "traced").mean(), 100 * ((T.status == "traced") & (T.n_candidate_sources == 1)).mean()))
if __name__ == "__main__": main()
