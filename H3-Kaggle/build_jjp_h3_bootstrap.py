"""Generate jjp_h3_bootstrap.py from the built runner notebook.

The five code cells become one plain Python script, so the notebook and the
script can never drift apart.  Refuses to write if a cell contains IPython
magics (those do not run in a plain script).
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / 'jjp_h3_runner.ipynb'
OUTPUT = HERE / 'jjp_h3_bootstrap.py'
STAGES = ['setup', 'models', 'canvases', 'workers', 'dispatch']

notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
cells = {cell.get('id'): ''.join(cell['source']) for cell in notebook['cells'] if cell.get('cell_type') == 'code'}

missing = [stage for stage in STAGES if stage not in cells]
if missing:
    raise SystemExit(f'the notebook has no cell(s) for: {missing}')

for stage in STAGES:
    source = cells[stage]
    for magic in ('!', '%', '?')[:0]:
        pass
    if re.search(r'^\s*[!%?]', source, re.MULTILINE):
        raise SystemExit(f'cell {stage} contains an IPython magic; it cannot run as a script')
    compile(source, stage, 'exec')

parts = [
    '#!/usr/bin/env python3',
    '"""JJP H3 on Kaggle - one-file bootstrap.',
    '',
    'Generated from jjp_h3_runner.ipynb; do not edit by hand.',
    '',
    'Run it in a Kaggle notebook with:',
    '    !curl -sL https://raw.githubusercontent.com/bothashaun-maker/jjp-h3-kaggle/main/H3-Kaggle/jjp_h3_bootstrap.py -o /kaggle/working/jjp.py',
    '    !python /kaggle/working/jjp.py',
    'or paste the file into a single cell and run it.',
    '"""',
    'import builtins',
    'import json',
    'import os',
    'import re',
    'import shutil',
    'import socket',
    'import subprocess',
    'import sys',
    'import tarfile',
    'import time',
    'import urllib.error',
    'import urllib.request',
    'from pathlib import Path',
    '',
]

for stage in STAGES:
    parts.append(f'\n# {"=" * 30} {stage} {"=" * 30}\n')
    parts.append(cells[stage].strip())
    parts.append('\n')

script = '\n'.join(parts)
compile(script, 'bootstrap', 'exec')
OUTPUT.write_text(script, encoding='utf-8')
print(f'wrote {OUTPUT.name}: {len(script):,} bytes, stages: {", ".join(STAGES)}')
