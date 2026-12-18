import sys, nbformat
from nbclient import NotebookClient
nb = nbformat.read("10_cortex_neurons.ipynb", as_version = 4)
NotebookClient(nb, timeout = -1, kernel_name = "python3", resources = {"metadata": {"path": "."}}).execute()
print("NOTEBOOK FINISHED", flush = True)
