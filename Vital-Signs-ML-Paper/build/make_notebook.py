"""Convert pipeline_cells.py (# %% cell markers) into a Jupyter notebook."""
import sys, re, nbformat
src = open(sys.argv[1]).read()
cells = []
for block in re.split(r'^# %%', src, flags=re.M)[1:]:
    head, _, body = block.partition('\n')
    if head.strip() == '[markdown]':
        md = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.strip('\n').split('\n'))
        cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip('\n')))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nb.metadata['language_info'] = {'name': 'python', 'version': '3.11'}
nbformat.write(nb, sys.argv[2]); print(len(cells), 'cells')
