"""Build jjp_h3_dataset.ipynb - the automatic H3 Dataset builder (CPU).

The kit is the proven AIQuest streaming-upload method (camera_common / camera_dataset /
camera_check_dataset), with the catalogue for the full JJP H3 production plan.
"""
import base64
import io
import json
import os
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE / 'kit'
OUT = HERE / 'jjp_h3_dataset.ipynb'

# The profiles the plan needs. Edit this list to build a smaller Dataset.
DEFAULT_PROFILES = ['core', 'pose', 'camera', 'encoder', 'speed', 'union2']

catalogue = json.loads((KIT / 'assets.json').read_text(encoding='utf-8'))
total = sum(asset['bytes'] for asset in catalogue['assets'])

blob = io.BytesIO()
with zipfile.ZipFile(blob, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ('jjp_common.py', 'jjp_dataset.py', 'jjp_check_dataset.py', 'assets.json'):
        archive.write(KIT / name, name)
KIT_B64 = base64.b64encode(blob.getvalue()).decode()

MD = f"""# JJP H3 - automatic Dataset builder (CPU)

**Accelerator: None. Internet: ON.** This notebook builds **one private Kaggle Dataset**
with every model the JJP H3 production plan needs, then hands you the Dataset link.

| profile | what it adds | files | size |
| --- | --- | --- | --- |
""" + '\n'.join(
    f"| `{profile}` | {catalogue['profiles'][profile]} | {len([a for a in catalogue['assets'] if profile in a['profiles']])} | "
    f"{sum(a['bytes'] for a in catalogue['assets'] if profile in a['profiles']) / 1024**3:.2f} GiB |"
    for profile in sorted(catalogue['profiles'])) + f"""

All profiles together: **{len(catalogue['assets'])} files, {total:,} bytes ({total / 1024**3:.2f} GiB)**.
Kaggle's limit is 200 GB per Dataset.

Every file is pinned to a Hugging Face repo **and revision**, with the exact byte count and
the real SHA-256, so a corrupted or swapped file is refused instead of uploaded.

## Before you run

1. **Settings -> Internet: ON** (it is off by default; without it nothing can be downloaded).
2. Add your Kaggle secrets: `KAGGLE_API_TOKEN` **or** `KAGGLE_USERNAME` + `KAGGLE_KEY`.
3. Run the one code cell. It prints `PRIVATE DATASET SUBMITTED: https://www.kaggle.com/datasets/...`
   when the upload is confirmed. Submission is not the same as Kaggle finishing processing.

Then attach that ONE Dataset to `jjp_h3_runner.ipynb` with **Add Input -> Your Datasets**.

> The builder never prints a credential, never deletes an attached file, and keeps every
> temporary download until the file has been uploaded and verified.
"""

CODE = f'''DATASET_OWNER = ""   # your Kaggle username if authentication does not expose it
PROFILES = {DEFAULT_PROFILES!r}   # edit: any of {sorted(catalogue['profiles'])}

from pathlib import Path
import base64, io, json, os, sys, zipfile, importlib

WORK = Path('/kaggle/working/jjp-h3-dataset')
RUNTIME = WORK/'runtime'
RUNTIME.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{KIT_B64}'))) as archive:
    for name in archive.namelist():
        assert Path(name).name == name
        (RUNTIME/name).write_bytes(archive.read(name))
sys.path.insert(0, str(RUNTIME))
importlib.invalidate_caches()
for name in ('jjp_common', 'jjp_dataset', 'jjp_check_dataset'):
    old = sys.modules.get(name)
    if old is not None and Path(getattr(old, '__file__', '')).parent == RUNTIME:
        sys.modules.pop(name, None)

from jjp_common import GIB, choose_scratch
from jjp_dataset import authenticated_api, create_dataset, select_profiles

catalogue = json.loads((RUNTIME/'assets.json').read_text(encoding='utf-8'))
selected = select_profiles(catalogue, PROFILES)
assets = selected['assets']
total = sum(asset['bytes'] for asset in assets)
print('profiles :', ', '.join(selected['selected_profiles']))
print('files    :', len(assets))
print('size     : {{:,}} bytes ({{:.2f}} GiB)'.format(total, total/GIB))
for profile in selected['selected_profiles']:
    chosen = [a for a in assets if profile in a['profiles']]
    print('  {{:8s}} {{:2d}} files {{:>15,}} B'.format(profile, len(chosen), sum(a['bytes'] for a in chosen)))

if total > 200 * GIB:
    raise SystemExit("This selection is bigger than Kaggle's 200 GB Dataset limit. Reduce PROFILES.")

# Only the largest file plus a reserve has to fit in local scratch.
peak = max(asset['bytes'] for asset in assets)
scratch = choose_scratch(peak + 2*GIB, [Path('/kaggle/temp'), Path('/tmp'), Path('/kaggle/working')], 'jjp-h3-builder')
api = authenticated_api()          # authenticate before any download
create_dataset(selected, WORK/'saved-dataset', Path('/kaggle/input'), scratch/'download-cache',
               DATASET_OWNER, api)
'''

AFTER = """## After the builder

- The builder prints `PRIVATE DATASET SUBMITTED: <url>`. Wait until Kaggle finishes
  processing it (a Dataset of this size takes a few minutes).
- Open `jjp_h3_runner.ipynb`, add that Dataset under **Add Input -> Your Datasets**, and
  run it with **GPU T4 x2** and **Internet ON**.
- The runner finds the files in `/kaggle/input` by name **and** verifies size + SHA-256
  before linking them into ComfyUI's model folders.
"""


def cell(kind, source, cell_id):
    lines = source.splitlines(keepends=True)
    return {'cell_type': kind, 'id': cell_id, 'metadata': {},
            'source': lines if kind == 'code' else source}


notebook = {
    'cells': [
        cell('markdown', MD, 'instructions'),
        cell('code', CODE, 'run'),
        cell('markdown', AFTER, 'after'),
    ],
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'kaggle': {'isInternetEnabled': True, 'isGpuEnabled': False, 'accelerator': 'none'},
    },
    'nbformat': 4,
    'nbformat_minor': 5,
}

OUT.write_text(json.dumps(notebook, indent=1), encoding='utf-8')
for entry in notebook['cells']:
    if entry['cell_type'] == 'code':
        compile(''.join(entry['source']), entry['id'], 'exec')
print(f'wrote {OUT} ({OUT.stat().st_size} bytes)')
print(f'catalogue: {len(catalogue["assets"])} files, {total:,} bytes, {total / 1024**3:.2f} GiB')
print('profiles:', ', '.join(DEFAULT_PROFILES))
