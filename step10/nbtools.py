"""Build and execute a notebook from a list of (kind, source) cells. Used only to produce the step8 notebooks."""
import nbformat
from nbclient import NotebookClient

def build(path, cells, execute=True, timeout=None):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(s.strip("\n")) if k == "md" else nbformat.v4.new_code_cell(s.strip("\n")) for k, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if execute:
        try:
            NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
        finally:
            nbformat.write(nb, path)
    else:
        nbformat.write(nb, path)
    print("wrote", path)
