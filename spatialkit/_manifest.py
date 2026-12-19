"""Manifest of the spatialkit source files (sha256), so a vendored copy can be checked against the source: `python spatialkit/_manifest.py` rewrites SPATIALKIT_VERSION."""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
FILES = ["__init__.py", "graphs.py", "composition.py", "holdout.py", "splithalf.py", "_manifest.py", "pyproject.toml", "README.md"]

def current():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}

def write():
    ver = [l.split('"')[1] for l in (HERE / "__init__.py").read_text().splitlines() if l.startswith("__version__")][0]
    (HERE / "SPATIALKIT_VERSION").write_text(json.dumps(dict(version=ver, sha256=current()), indent=1) + "\n")

if __name__ == "__main__": write(); print(open(HERE / "SPATIALKIT_VERSION").read())
