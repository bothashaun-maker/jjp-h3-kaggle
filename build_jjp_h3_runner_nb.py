"""Build jjp_h3_runner.ipynb - the GPU runner for the JJP H3 production plan.

Cells:
  setup     ComfyUI v0.45.6 + the pi-Flow and Plato's Key packs, with a network preflight
  models    find the pinned models in /kaggle/input and link them into ComfyUI's folders
  canvases  install the three canvases and list what each one needs
  workers   start one or two ComfyUI workers, one per T4, check every node type, tunnel
  dispatch  build API prompts from a canvas and share the shot list across the workers
"""
import base64
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE / 'kit'
CANVASES = HERE / 'canvases'
OUT = HERE / 'jjp_h3_runner.ipynb'

COMFY_VERSION = 'v0.45.6'
PIFLOW_COMMIT = 'f259c78d494b16536626617104383ec0d88c0960'
TE_PK_COMMIT = '1a7a299df73b823d09d5430fa398bdd5dad85605'

blob = io.BytesIO()
with zipfile.ZipFile(blob, 'w', zipfile.ZIP_DEFLATED) as archive:
    archive.write(KIT / 'jjp_common.py', 'jjp_common.py')
    archive.write(KIT / 'assets.json', 'assets.json')
KIT_B64 = base64.b64encode(blob.getvalue()).decode()

CANVAS_FILES = ('jjp_h3_union_pose.json', 'jjp_h3_union_depth.json', 'jjp_h3_pi_speed.json')
canvases = {name: json.loads((CANVASES / name).read_text(encoding='utf-8')) for name in CANVAS_FILES}
CANVAS_B64 = {name: base64.b64encode(json.dumps(canvases[name]).encode()).decode()
              for name in CANVAS_FILES}
NODE_REQ = json.loads((CANVASES / 'node_requirements.json').read_text(encoding='utf-8'))

MD = """# JJP H3 - MiniMax H3 production runner (Kaggle, GPU T4 x2)

**Accelerator: GPU T4 x2. Internet: ON.** This notebook installs ComfyUI and the two node
packs the canvases need, links the pinned models from your Kaggle Dataset, starts **one
ComfyUI worker per T4**, opens a Cloudflare tunnel to each, and shares a shot list across
the workers.

## Order of work

| cell | what it does |
| --- | --- |
| 1 setup | ComfyUI `v0.45.6` (pi-Flow needs 0.45.0+), ComfyUI-piFlow, ComfyUI-H3-Text-Encoders, every dependency |
| 2 models | finds the files in `/kaggle/input` at any depth, checks size + SHA-256, links them into `ComfyUI/models/...` |
| 3 canvases | installs the three canvases and prints what each one needs |
| 4 workers | starts worker A on T4 0 and worker B on T4 1, checks every node type, opens a tunnel per worker |
| 5 dispatch | turns a shot list into API prompts and sends them to whichever worker has the shorter queue |

## The canvases

| canvas | route | control input |
| --- | --- | --- |
| `jjp_h3_union_pose.json` | Fun ControlNet Union + SDPose (official Comfy-Org template) | a dance/reference video; the built-in subgraph extracts the skeleton |
| `jjp_h3_union_depth.json` | Fun ControlNet Union, Blockout depth (no subgraph, API-submittable) | the Blockout depth pass as a video |
| `jjp_h3_pi_speed.json` | pi-H3 1.5 DWD, 2-step and 4-step (ComfyUI-piFlow) | first/last frame images |

## Two T4s, two workers

The plan is explicit: the T4s are **two independent workers**, never one pooled 32 GB GPU.
Each worker gets its own GPU, its own queue, its own output folder and its own tunnel.
Start with `WORKERS = 1`; only switch to 2 once a shot has rendered correctly on worker A.

## Before you run

1. **Settings -> Internet: ON** (off by default; cell 1 checks this and says so).
2. **Add Input -> Your Datasets -> your JJP H3 models Dataset** (from `jjp_h3_dataset.ipynb`).
3. **Add Input -> Your Datasets -> your media** (reference stills, the song, the depth pass).
4. Run the cells in order.
"""

SETUP = r'''# --- 1. ComfyUI and the two node packs -----------------------------------------
import os, sys, json, shutil, subprocess, time, hashlib, re, tarfile, socket, urllib.error, urllib.request
from pathlib import Path

WORK = Path('/kaggle/working/jjp-h3')
COMFY = WORK/'ComfyUI'
WORK.mkdir(parents=True, exist_ok=True)
COMFY_VERSION = '__COMFY_VERSION__'
PACKS = [
    ('ComfyUI-piFlow', 'https://github.com/Lakonik/ComfyUI-piflow.git', '__PIFLOW_COMMIT__'),
    ('ComfyUI-H3-Text-Encoders', 'https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders.git', '__TE_PK_COMMIT__'),
]


def run(cmd, cwd=None, check=True, env=None):
    print('$', ' '.join(str(part) for part in cmd), flush=True)
    result = subprocess.run([str(part) for part in cmd], cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = (result.stdout or '').strip().splitlines()[-25:]
    print('\n'.join(tail), flush=True)
    if check and result.returncode:
        raise SystemExit(f'Command failed ({result.returncode}): {" ".join(str(part) for part in cmd)}')
    return result


# --- network preflight ----------------------------------------------------------
# Kaggle only gives a session outbound internet when the notebook setting "Internet"
# is ON. With it off every host fails like this:
#     fatal: unable to access 'https://github.com/...': Could not resolve host: github.com
# That is a session setting, not a code problem, so name it before wasting a clone.
def probe(host):
    try:
        socket.getaddrinfo(host, 443)
    except OSError as error:
        return f'DNS failed: {error}'
    try:
        urllib.request.urlopen(f'https://{host}/', timeout=15).close()
        return 'ok'
    except urllib.error.HTTPError:
        return 'ok'
    except Exception as error:
        return f'HTTPS failed: {type(error).__name__}: {error}'


print('network check', flush=True)
results = {host: probe(host) for host in ('github.com', 'raw.githubusercontent.com', 'pypi.org',
                                          'huggingface.co', 'cloudflare-dns.com')}
for host, state in results.items():
    print(f'  {host:26s} {state}', flush=True)
offline = [host for host, state in results.items() if state != 'ok']
if offline:
    raise SystemExit(
        '\n' + '=' * 74 +
        '\nThis Kaggle session has no outbound internet, so nothing can be installed.\n'
        + '\n'.join(f'  {host:26s} {results[host]}' for host in offline) +
        '\n\nFix it in the notebook editor, then re-run this cell from the top:'
        '\n  1. Settings panel (right side) -> Accelerator: GPU T4 x2'
        '\n  2. Settings panel -> Internet: ON   (it defaults to Off)'
        '\n  3. If it says "Provider integration required" or is greyed out: your Kaggle'
        '\n     account must accept the accelerated-internet terms once, at'
        '\n     kaggle.com -> Settings -> Accelerated Internet.'
        '\n\nNothing was downloaded, so nothing is half-installed.\n' + '=' * 74)


def fetch_github(owner_repo, ref, destination):
    """Clone the pinned commit, or download the same ref as a tarball if git is blocked."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        print('already present:', destination, flush=True)
        return
    clone = run(['git', 'clone', '--depth', '1', f'https://github.com/{owner_repo}.git', str(destination)], check=False)
    if clone.returncode == 0:
        fetched = run(['git', '-C', str(destination), 'fetch', '-q', '--depth', '1', 'origin', ref], check=False)
        if fetched.returncode == 0:
            run(['git', '-C', str(destination), 'reset', '-q', '--hard', 'FETCH_HEAD'])
            print(f'  pinned {owner_repo} @ {ref}', flush=True)
            return
    if destination.exists():
        shutil.rmtree(destination)
    # tags, branches and plain commit ids all have a codeload tarball
    for kind in ('refs/tags', 'refs/heads', ''):
        url = f'https://codeload.github.com/{owner_repo}/tar.gz/{kind}/{ref}' if kind \
            else f'https://codeload.github.com/{owner_repo}/tar.gz/{ref}'
        archive = WORK/f'{destination.name}.tar.gz'
        try:
            urllib.request.urlretrieve(url, archive)
        except Exception as error:
            print(f'  {kind or "commit"}: {type(error).__name__}: {getattr(error, "reason", None) or error}', flush=True)
            continue
        if not archive.exists() or archive.stat().st_size < 1024:
            archive.unlink(missing_ok=True)
            continue
        extract = WORK/f'.x_{destination.name}'
        extract.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as handle:
            handle.extractall(extract, filter='data')
        inner = [path for path in extract.iterdir() if path.is_dir()]
        if len(inner) != 1:
            shutil.rmtree(extract, ignore_errors=True)
            archive.unlink(missing_ok=True)
            continue
        inner[0].rename(destination)
        shutil.rmtree(extract, ignore_errors=True)
        archive.unlink(missing_ok=True)
        print(f'  downloaded {owner_repo} @ {ref} as a tarball', flush=True)
        return
    raise SystemExit(f'could not get {owner_repo} @ {ref} by clone or tarball')


# --- ComfyUI ---------------------------------------------------------------------
if not COMFY.exists():
    fetch_github('comfyanonymous/ComfyUI', COMFY_VERSION, COMFY)
    print('ComfyUI', COMFY_VERSION, flush=True)
else:
    print('ComfyUI already present:', COMFY, flush=True)

run([sys.executable, '-m', 'pip', 'install', '--quiet', '-r', str(COMFY/'requirements.txt')], cwd=str(COMFY))
print('torch:', run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())']).stdout.strip(), flush=True)

nodes = COMFY/'custom_nodes'
nodes.mkdir(parents=True, exist_ok=True)
for name, url, commit in PACKS:
    fetch_github(url.replace('https://github.com/', '').removesuffix('.git'), commit, nodes/name)

# Every pack needs its own dependencies; one missing module kills the whole pack.
# Install one package at a time so a single bad wheel cannot stop the rest.
def requirements_of(folder):
    path = Path(folder)/'requirements.txt'
    if not path.exists():
        return []
    packages = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if not line or line.startswith('-'):
            continue
        packages.append(line)
    return packages


for name, url, commit in PACKS:
    folder = nodes/name
    for package in requirements_of(folder):
        print('installing', package, flush=True)
        result = run([sys.executable, '-m', 'pip', 'install', '--quiet', package], check=False)
        if result.returncode:
            print('  FAILED (continuing):', package, flush=True)

print('setup done', flush=True)
'''

MODELS = r'''# --- 2. Link the pinned models into ComfyUI ---------------------------------------
import base64, hashlib, importlib, io, json, os, shutil, sys, zipfile
from pathlib import Path

WORK = Path('/kaggle/working/jjp-h3')
COMFY = WORK/'ComfyUI'
RUNTIME = WORK/'runtime'
RUNTIME.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('__KIT_B64__'))) as archive:
    for name in archive.namelist():
        (RUNTIME/name).write_bytes(archive.read(name))
sys.path.insert(0, str(RUNTIME))
importlib.invalidate_caches()
old = sys.modules.get('jjp_common')
if old is not None and Path(getattr(old, '__file__', '')).parent == RUNTIME:
    sys.modules.pop('jjp_common', None)
from jjp_common import GIB, sha256

CATALOGUE = json.loads((RUNTIME/'assets.json').read_text(encoding='utf-8'))
INPUT = Path('/kaggle/input')
# Anything not in the Inputs is downloaded from its pinned source (all 19 files are public).
# Set this to False to use only the attached Dataset.
DOWNLOAD_MISSING = True

print('attached inputs:', flush=True)
if not INPUT.exists():
    print('  /kaggle/input does not exist - attach the Dataset first', flush=True)
else:
    for directory, folders, files in os.walk(INPUT):
        depth = len(Path(directory).relative_to(INPUT).parts)
        if depth > 2:
            continue
        total = sum((Path(directory)/name).stat().st_size for name in files)
        print(f'  {directory}: {len(files)} files, {total/GIB:.2f} GiB', flush=True)

# Find every asset by name at any depth, then verify size + SHA-256 before using it.
index = {}
for directory, _, files in os.walk(INPUT) if INPUT.exists() else ():
    for name in files:
        index.setdefault(name, []).append(Path(directory)/name)

linked, missing = [], []
for asset in CATALOGUE['assets']:
    source = None
    for candidate in index.get(asset['name'], []):
        if candidate.stat().st_size != asset['bytes']:
            continue
        print('checking', asset['name'], flush=True)
        if sha256(candidate) == asset['sha256']:
            source = candidate
            break
    if source is None:
        missing.append(asset)
        continue
    target = COMFY/'models'/asset['comfy_folder']/asset['name']
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        target.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, target)
    linked.append(asset)

print()
print(f'linked {len(linked)} of {len(CATALOGUE["assets"])} files', flush=True)
for asset in linked:
    print(f'  OK   {asset["comfy_folder"]}/{asset["name"]}', flush=True)
if missing:
    print()
    print(f'missing {len(missing)} file(s) from the attached Inputs:', flush=True)
    for asset in missing:
        profiles = ','.join(asset.get('profiles', []))
        print(f'  --   {asset["comfy_folder"]}/{asset["name"]}  ({profiles})  {asset["bytes"]/GIB:.2f} GiB', flush=True)
    print()
    total = sum(asset['bytes'] for asset in missing)
    (COMFY/'models').mkdir(parents=True, exist_ok=True)
    room = shutil.disk_usage(COMFY/'models').free
    print(f'they total {total/GIB:.2f} GiB; this session has {room/GIB:.2f} GiB free in {COMFY}', flush=True)
    if DOWNLOAD_MISSING and total <= room - 4 * GIB:
        from jjp_common import transfer
        print('downloading them now, smallest first (a Dataset is faster on the next run):', flush=True)
        for asset in sorted(missing, key=lambda item: item['bytes']):
            target = COMFY/'models'/asset['comfy_folder']/asset['name']
            print(f'  getting {asset["name"]} ({asset["bytes"]/GIB:.2f} GiB)', flush=True)
            try:
                transfer(asset, target)
                linked.append(asset)
                print(f'  OK   {asset["comfy_folder"]}/{asset["name"]}', flush=True)
            except Exception as error:
                print(f'  FAILED {asset["name"]}: {type(error).__name__}: {error}', flush=True)
        missing = [asset for asset in missing if asset not in linked]
        print()
        print(f'linked {len(linked)} of {len(CATALOGUE["assets"])} files after the downloads', flush=True)
    elif DOWNLOAD_MISSING:
        print(f'Not enough free space to fetch them here. Build {"jjp_h3_dataset"}.ipynb instead,', flush=True)
        print('or set PROFILES to a smaller set in the dataset notebook and attach that Dataset.', flush=True)
    else:
        print('DOWNLOAD_MISSING is False: attach the Dataset built by jjp_h3_dataset.ipynb instead.', flush=True)
if missing:
    print()
    print('The runner still starts: every canvas needs only some of these files.', flush=True)
'''

CANVAS_CELL = r'''# --- 3. Install the canvases ------------------------------------------------------
import base64, json, shutil
from pathlib import Path

WORK = Path('/kaggle/working/jjp-h3')
COMFY = WORK/'ComfyUI'
CANVASES = {
    'jjp_h3_union_pose.json': '__CANVAS_pose__',
    'jjp_h3_union_depth.json': '__CANVAS_depth__',
    'jjp_h3_pi_speed.json': '__CANVAS_speed__',
}
REQUIREMENTS = __NODE_REQ__

target = COMFY/'user'/'default'/'workflows'
target.mkdir(parents=True, exist_ok=True)
mirror = WORK/'canvases'
mirror.mkdir(parents=True, exist_ok=True)
for name, blob in CANVASES.items():
    graph = json.loads(base64.b64decode(blob).decode('utf-8'))
    text = json.dumps(graph, indent=1)
    (target/name).write_text(text, encoding='utf-8')
    (mirror/name).write_text(text, encoding='utf-8')
    print(f'installed {name}: {len(graph.get("nodes", []))} nodes, {len(graph.get("links", []))} links', flush=True)

print()
for name, info in REQUIREMENTS.items():
    print(f'--- {name}', flush=True)
    for node_type, owner in sorted(info['types'].items()):
        if owner == 'frontend-only':
            continue
        print(f'    {node_type:34s} {owner}', flush=True)
print()
print('Open a canvas from the ComfyUI Workflows menu.', flush=True)
'''

WORKERS = r'''# --- 4. Workers: one ComfyUI per T4, each with its own queue and tunnel ------------
import atexit, json, os, re, signal, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

WORK = Path('/kaggle/working/jjp-h3')
COMFY = WORK/'ComfyUI'
WORKER_COUNT = 1      # 1 = worker A only. Set 2 after worker A renders one shot correctly.
WORKER_NAMES = ['worker-a', 'worker-b']
WORKER_PORTS = [8188, 8189]

REQUIREMENTS = __NODE_REQ__
CANVAS_FILES = ['jjp_h3_union_pose.json', 'jjp_h3_union_depth.json', 'jjp_h3_pi_speed.json']


def stop_previous(name):
    """Kill a worker we started earlier; a stale process answers on the port."""
    pid_file = WORK/f'{name}.pid'
    if not pid_file.exists():
        return
    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        pid_file.unlink(missing_ok=True)
        return
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            time.sleep(0.5)
            try:
                os.kill(pid, 0)
            except OSError:
                break
        else:
            os.kill(pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
    except OSError:
        pass
    pid_file.unlink(missing_ok=True)


def wait_for(port, timeout=420):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/system_stats', timeout=5) as response:
                return json.loads(response.read())
        except Exception:
            time.sleep(2)
    return None


def object_info(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/object_info', timeout=120) as response:
        return json.loads(response.read())


def dns_published(host):
    """Ask Cloudflare's DNS-over-HTTPS directly: no resolver caches a negative answer."""
    try:
        request = urllib.request.Request(f'https://cloudflare-dns.com/dns-query?name={host}&type=A',
                                         headers={'accept': 'application/dns-json'})
        return bool(json.loads(urllib.request.urlopen(request, timeout=8).read()).get('Answer'))
    except Exception:
        return None


CLOUDFLARED = '/tmp/cloudflared'
if not Path(CLOUDFLARED).exists():
    urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',
                               CLOUDFLARED)
    os.chmod(CLOUDFLARED, os.stat(CLOUDFLARED).st_mode | 0o111)
    print('downloaded cloudflared', flush=True)


def start_tunnel(port, attempts=6, wait_per_attempt=90):
    """Returns {'url','ready','log'} and never raises: a tunnel failure must not kill the cell."""
    for attempt in range(1, attempts + 1):
        process = subprocess.Popen([CLOUDFLARED, 'tunnel', '--url', f'http://127.0.0.1:{port}',
                                    '--no-autoupdate', '--protocol', 'http2'],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        atexit.register(process.kill)
        (WORK/f'tunnel-{port}.pid').write_text(str(process.pid))
        lines = []
        with open(WORK/f'cloudflared-{port}.log', 'a', encoding='utf-8') as sink:
            def drain():
                for line in process.stdout:
                    line = line.rstrip()
                    lines.append(line)
                    sink.write(line + '\n')
                    sink.flush()
            import threading
            threading.Thread(target=drain, daemon=True).start()

            url = None
            registered = False
            deadline = time.time() + wait_per_attempt
            while time.time() < deadline and process.poll() is None:
                time.sleep(2)
                joined = '\n'.join(lines)
                match = re.search(r'https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com', joined)
                if match:
                    url = match.group(0)
                if 'Registered tunnel connection' in joined:
                    registered = True
                if url and registered:
                    break

        state = {'url': url, 'registered': registered, 'ready': False, 'log': lines[-12:]}
        if url and registered:
            host = url.split('//', 1)[1]
            published = None
            waited = 0
            while waited < 60:
                published = dns_published(host)
                if published:
                    break
                if published is None and waited >= 15:
                    published = True
                    break
                time.sleep(3)
                waited += 3
            state['ready'] = bool(published)
            return state
        try:
            process.kill()
        except Exception:
            pass
        limited = any('429' in line or 'Tunnelstore request failed' in line for line in lines)
        print(f'  attempt {attempt}/{attempts}: ' + ('HTTP 429, rate limited' if limited else 'no link yet'), flush=True)
        for line in lines[-3:]:
            print('     ', line[:170], flush=True)
        time.sleep(min(8 * attempt, 40))
    return {'url': None, 'ready': False, 'log': []}


def gpu_list():
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total',
                                           '--format=csv,noheader'], text=True)
        return output.strip().splitlines()
    except Exception:
        return []


print('GPUs:', flush=True)
for line in gpu_list():
    print('  ', line, flush=True)

started = []
for index in range(min(WORKER_COUNT, len(WORKER_NAMES))):
    name = WORKER_NAMES[index]
    port = WORKER_PORTS[index]
    stop_previous(name)
    folder = WORK/name
    for sub in ('output', 'input', 'user', 'temp'):
        (folder/sub).mkdir(parents=True, exist_ok=True)
    log = WORK/f'{name}.log'
    environment = dict(os.environ)
    environment['CUDA_VISIBLE_DEVICES'] = str(index)
    command = [sys.executable, 'main.py', '--port', str(port), '--cuda-device', '0',
               '--output-directory', str(folder/'output'), '--input-directory', str(folder/'input'),
               '--user-directory', str(folder/'user'), '--temp-directory', str(folder/'temp'),
               '--reserve-vram', '1']
    print(f'starting {name} on GPU {index} (port {port})', flush=True)
    with open(log, 'a', buffering=1) as sink:
        process = subprocess.Popen(command, cwd=str(COMFY), env=environment,
                                   stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
    (WORK/f'{name}.pid').write_text(str(process.pid))
    atexit.register(process.kill)
    stats = wait_for(port)
    if stats is None:
        print(f'{name} did not answer on port {port}; log tail:', flush=True)
        print('\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-30:]), flush=True)
        continue
    started.append({'name': name, 'port': port, 'gpu': index, 'pid': process.pid, 'folder': folder})
    print(f'{name} is up (pid {process.pid})', flush=True)

# Check that every node type the canvases need really exists in this install.
if started:
    info = object_info(started[0]['port'])
    available = set(info)
    print()
    print('node type check:', flush=True)
    for canvas in CANVAS_FILES:
        needed = {kind for kind, owner in REQUIREMENTS[canvas]['types'].items() if owner != 'frontend-only'}
        missing = sorted(kind for kind in needed if kind not in available)
        print(f'  {canvas}: {len(needed)-len(missing)}/{len(needed)} node types present', flush=True)
        if missing:
            print('     missing:', ', '.join(missing), flush=True)

print()
print('=' * 74, flush=True)
WORKERS_STATE = []
for worker in started:
    tunnel = start_tunnel(worker['port'])
    worker['url'] = tunnel.get('url')
    worker['ready'] = tunnel.get('ready')
    WORKERS_STATE.append({'name': worker['name'], 'port': worker['port'], 'gpu': worker['gpu'],
                          'url': worker['url'], 'ready': worker['ready'],
                          'folder': str(worker['folder'])})
    print(f"{worker['name']} (GPU {worker['gpu']}): " + (tunnel.get('url') or 'no link yet'), flush=True)
    if tunnel.get('url') and not tunnel.get('ready'):
        print('   the name is not in DNS yet - wait a minute before opening it', flush=True)
print('=' * 74, flush=True)
print('WORKERS_STATE =', json.dumps(WORKERS_STATE), flush=True)
'''

DISPATCH = r'''# --- 5. Share the shot list across the workers -------------------------------------
import json, os, time, urllib.error, urllib.request
from pathlib import Path

WORK = globals().get('WORK') or Path('/kaggle/working/jjp-h3')

# The workers started in cell 4. If you ran that cell, WORKERS_STATE is already set.
WORKERS = globals().get('WORKERS_STATE') or globals().get('WORKERS') or json.loads(os.environ.get('JJP_WORKERS', '[]'))

# The canvases that can be sent as an API prompt (no subgraph instances).
CANVAS = 'jjp_h3_union_depth.json'

# --- your shot list ---------------------------------------------------------------
# Each shot: an id, the prompt, the control video (depth pass / pose video), the
# character reference (optional), the length in frames and the seed.
DEFAULT_SHOTS = [
    {
        'id': 'shot-001',
        'prompt': 'Scene: a quiet stone chapel at dawn. Performer: a woman in a dark blue '
                  'dress stands still, face toward camera. Camera: medium shot, slow push in. '
                  'Lighting: cold window light. Visual style: cinematic realism. '
                  'Negative: no anime, no text overlays, no extra limbs, no camera cuts.',
        'control_video': 'jjp_depth_pass.mp4',
        'ref_image': '',
        'length': 124,
        'seed': 123456789,
    },
]
# Edit DEFAULT_SHOTS above, or set SHOTS_OVERRIDE before running this cell.
SHOTS = globals().get('SHOTS_OVERRIDE') or DEFAULT_SHOTS
# ----------------------------------------------------------------------------------

WIDGET_TYPES = {'INT', 'FLOAT', 'STRING', 'BOOLEAN', 'COMBO'}


def get_json(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def widget_names(info, node_type):
    """The widget input names of a node type, in the order the frontend stores them."""
    definition = info.get(node_type) or {}
    order = definition.get('input_order') or {}
    names = list(order.get('required', [])) + list(order.get('optional', []))
    inputs = definition.get('input') or {}
    result = []
    for name in names:
        spec = (inputs.get('required', {}).get(name) or inputs.get('optional', {}).get(name))
        if not spec:
            continue
        kind = spec[0]
        if isinstance(kind, list):
            kind = kind[0]
        if kind in WIDGET_TYPES:
            result.append(name)
    return result


def canvas_to_prompt(graph, info):
    """UI canvas -> ComfyUI API prompt, using the live node definitions for widget names."""
    nodes = {node['id']: node for node in graph['nodes']}
    rows = {}
    for link in graph['links']:
        if isinstance(link, dict):
            rows[link['id']] = (link['origin_id'], link['origin_slot'])
        else:
            rows[link[0]] = (link[1], link[2])
    prompt = {}
    for node in graph['nodes']:
        if node.get('type') == 'MarkdownNote':
            continue
        inputs = {}
        for entry in node.get('inputs', []) or []:
            link = entry.get('link')
            if link is None or link not in rows:
                continue
            origin, slot = rows[link]
            inputs[entry['name']] = [str(origin), slot]
        named = node.get('widgets_values_named')
        if named:
            for name, value in named.items():
                inputs[name] = value
        elif node.get('widgets_values'):
            names = widget_names(info, node['type'])
            for position, value in enumerate(node['widgets_values']):
                if position < len(names):
                    inputs[names[position]] = value
        prompt[str(node['id'])] = {'class_type': node['type'], 'inputs': inputs}
    return prompt


def find_node(prompt, class_type):
    for node_id, entry in prompt.items():
        if entry['class_type'] == class_type:
            return node_id, entry
    return None, None


def patch_shot(prompt, shot):
    """Apply the shot card to the graph."""
    node_id, entry = find_node(prompt, 'MiniMaxH3ReferenceToVideo')
    if entry is None:
        raise RuntimeError('the canvas has no MiniMaxH3ReferenceToVideo node')
    entry['inputs']['prompt'] = shot['prompt']
    entry['inputs']['length'] = shot.get('length', 124)
    for name in ('ref_images.ref_image_0', 'ref_images.ref_image_1', 'ref_images.ref_image_2'):
        entry['inputs'].pop(name, None)
    if shot.get('ref_image'):
        entry['inputs']['ref_images.ref_image_0'] = shot['ref_image']
    node_id, entry = find_node(prompt, 'LoadVideo')
    if entry is not None and shot.get('control_video'):
        entry['inputs']['file'] = shot['control_video']
    node_id, entry = find_node(prompt, 'RandomNoise')
    if entry is not None and shot.get('seed') is not None:
        entry['inputs']['noise_seed'] = shot['seed']
    node_id, entry = find_node(prompt, 'SaveVideo')
    if entry is not None:
        entry['inputs']['filename_prefix'] = f"jjp/{shot['id']}"
    return prompt


def queue_depth(port):
    try:
        return len(get_json(f'http://127.0.0.1:{port}/queue', timeout=30).get('queue_running', [])) + \
               len(get_json(f'http://127.0.0.1:{port}/queue', timeout=30).get('queue_pending', []))
    except Exception:
        return 0


def submit(port, prompt, client_id):
    body = json.dumps({'prompt': prompt, 'client_id': client_id}).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}/prompt', data=body,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return {'error': error.read().decode('utf-8', 'replace')[:600]}


def history(port, prompt_id):
    try:
        return get_json(f'http://127.0.0.1:{port}/history/{prompt_id}', timeout=30).get(prompt_id)
    except Exception:
        return None


if not WORKERS:
    print('No workers are running. Run cell 4 first.', flush=True)
else:
    graph = json.loads((WORK/'canvases'/CANVAS).read_text(encoding='utf-8'))
    info = get_json(f'http://127.0.0.1:{WORKERS[0]["port"]}/object_info')
    prompt = canvas_to_prompt(graph, info)
    print(f'API prompt built from {CANVAS}: {len(prompt)} nodes', flush=True)

    sent = []
    assigned = {}          # jobs this dispatcher has sent, per port
    for shot in SHOTS:
        if not shot.get('control_video'):
            print(f"skip {shot['id']}: no control_video", flush=True)
            continue
        if len(WORKERS) == 1:
            worker = WORKERS[0]
        else:
            # share the load: the server's own queue plus what we already sent here
            worker = min(WORKERS, key=lambda item: queue_depth(item['port']) + assigned.get(item['port'], 0))
        shot_prompt = patch_shot(json.loads(json.dumps(prompt)), shot)
        result = submit(worker['port'], shot_prompt, f"jjp-{shot['id']}")
        if 'error' in result:
            print(f"FAILED {shot['id']} on {worker['name']}: {result['error']}", flush=True)
            continue
        assigned[worker['port']] = assigned.get(worker['port'], 0) + 1
        sent.append({'shot': shot['id'], 'worker': worker['name'], 'port': worker['port'],
                     'prompt_id': result.get('prompt_id')})
        print(f"queued {shot['id']} on {worker['name']} ({result.get('prompt_id')})", flush=True)

    if sent:
        print()
        print('waiting for the renders (Ctrl-C stops waiting, the workers keep going):', flush=True)
        deadline = time.time() + 60 * 60 * 6
        while time.time() < deadline:
            done = 0
            for entry in sent:
                record = history(entry['port'], entry['prompt_id'])
                if record and record.get('status', {}).get('completed'):
                    done += 1
                    outputs = []
                    for value in (record.get('outputs') or {}).values():
                        for kind, entries in value.items():
                            if isinstance(entries, list):
                                for item in entries:
                                    if isinstance(item, dict) and 'filename' in item:
                                        outputs.append(item['filename'])
                    print(f"  {entry['shot']} finished on {entry['worker']}: {outputs}", flush=True)
                elif record and record.get('status', {}).get('status_str') == 'error':
                    print(f"  {entry['shot']} ERROR on {entry['worker']}: {str(record.get('status'))[:300]}", flush=True)
            if done == len(sent):
                print('all shots finished', flush=True)
                break
            time.sleep(20)
'''

CELLS = [
    ('markdown', MD, 'instructions'),
    ('code', SETUP, 'setup'),
    ('code', MODELS, 'models'),
    ('code', CANVAS_CELL, 'canvases'),
    ('code', WORKERS, 'workers'),
    ('code', DISPATCH, 'dispatch'),
]


def cell(kind, source, cell_id):
    lines = source.splitlines(keepends=True)
    return {'cell_type': kind, 'id': cell_id, 'metadata': {},
            'source': lines if kind == 'code' else source}


cells = []
for kind, source, cell_id in CELLS:
    text = source
    if cell_id == 'setup':
        text = (text.replace('__COMFY_VERSION__', COMFY_VERSION)
                    .replace('__PIFLOW_COMMIT__', PIFLOW_COMMIT)
                    .replace('__TE_PK_COMMIT__', TE_PK_COMMIT))
    elif cell_id == 'models':
        text = text.replace('__KIT_B64__', KIT_B64)
    elif cell_id == 'canvases':
        text = (text.replace('__CANVAS_pose__', CANVAS_B64['jjp_h3_union_pose.json'])
                    .replace('__CANVAS_depth__', CANVAS_B64['jjp_h3_union_depth.json'])
                    .replace('__CANVAS_speed__', CANVAS_B64['jjp_h3_pi_speed.json'])
                    .replace('__NODE_REQ__', json.dumps(NODE_REQ)))
    elif cell_id == 'workers':
        text = text.replace('__NODE_REQ__', json.dumps(NODE_REQ))
    cells.append(cell(kind, text, cell_id))

notebook = {
    'cells': cells,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'kaggle': {'isInternetEnabled': True, 'isGpuEnabled': True, 'accelerator': 'gpu'},
    },
    'nbformat': 4,
    'nbformat_minor': 5,
}

for entry in notebook['cells']:
    if entry['cell_type'] == 'code':
        compile(''.join(entry['source']), entry['id'], 'exec')
OUT.write_text(json.dumps(notebook, indent=1), encoding='utf-8')
print(f'wrote {OUT} ({OUT.stat().st_size} bytes)')
print('cells:', [entry['id'] for entry in notebook['cells']])
