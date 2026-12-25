"""Extract reusable routines from independent notebook cells. No notebook execution."""
from pathlib import Path
import nbformat as nb

base = Path(__file__).resolve().parents[1]

def extract():
    sources = {}
    for file in sorted((base/'studies').glob('A-*/A0[123456]-*.ipynb')):
        for cell in nb.read(file,4).cells:
            if not cell.source.startswith("# Shared implementation"):
                continue
            key = cell.source.splitlines()[0]
            code = cell.source.split("\nX = pd.DataFrame")[0].strip()
            if sources.setdefault(key,code) != code:
                raise ValueError(f"Different implementations in {file} for {key}")
    assert len(sources)==2
    return ('"""Extracted by tools/extract.py from the study notebooks."""\n'
            'import numpy as np\nfrom rdkit import Chem\n\n\n'+'\n\n\n'.join(sources.values())+'\n')

if __name__ == "__main__":
    (base/'src/molml/dipole.py').write_text(extract())
