"""Execute each study in its own kernel and export the full reading copy."""
import sys, os, base64
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT/'studies/A-molecular-properties'

def export(book, path):
    chunks = []
    number = 0
    for cell in book.cells:
        if cell.cell_type == 'markdown':
            chunks.append(cell.source)
            continue
        chunks.append('```python\n'+cell.source+'\n```')
        for output in cell.outputs:
            data = output.get('data',{})
            if 'image/png' in data:
                number += 1
                figure = f'figures/{path.stem}-{number}.png'
                (folder/figure).write_bytes(base64.b64decode(data['image/png']))
                chunks.append(f'![{path.stem} · result {number}]({figure})')
            elif output.output_type=='stream':
                chunks.append('```text\n'+'\n'.join(line.rstrip() for line in output.text.rstrip().splitlines())+'\n```')
            elif 'text/plain' in data:
                chunks.append('```text\n'+data['text/plain']+'\n```')
    path.with_suffix('.md').write_text('\n\n'.join(chunks)+'\n')

def run(path):
    print('Running',path.name,flush=True)
    book = nb.read(path, as_version=4)
    NotebookClient(book, timeout=240, kernel_name='python3',store_widget_state=True,
                   record_timing=False).execute(cwd=str(ROOT))
    for cell in book.cells:
        if cell.cell_type=='code':
            cell.outputs = [o for o in cell.outputs
                            if 'application/vnd.jupyter.widget-view+json' not in o.get('data',{})]
            for o in cell.outputs:
                if o.output_type=='stream' and o.name=='stderr':
                    print(o.text[:300])
    book.metadata.pop('widgets',None)
    book.metadata.language_info = {'name':'python'}
    nb.validate(book)
    nb.write(book,path)
    export(book,path)

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for path in sorted(folder.glob('A*.ipynb')):
        if len(sys.argv)==1 or path.name[:3] in sys.argv[1:]:
            run(path)
