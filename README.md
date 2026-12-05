# JJP H3 on Kaggle — MiniMax H3 music-video pipeline

Implementation of the **JJP Integrated AI Music Video Production Plan v1.1** for Kaggle:
an automatic dataset builder that ships every model the plan needs, a runner that installs
every node, and three ComfyUI canvases for the H3 routes.

Two notebooks, one order:

| File | What it is | Accelerator |
|---|---|---|
| [`jjp_h3_dataset.ipynb`](./jjp_h3_dataset.ipynb) | Builds and uploads a **private** Kaggle Dataset with every pinned model | CPU (Internet **ON**) |
| [`jjp_h3_runner.ipynb`](./jjp_h3_runner.ipynb) | Installs ComfyUI + node packs, links the models, starts **2 workers on the 2 T4s**, installs the canvases, dispatches shots | GPU T4 ×2 (Internet **ON**) |
| [`jjp_h3_bootstrap.py`](./jjp_h3_bootstrap.py) | The runner as one plain script, generated from the notebook (no drift) | same |

## Run order

1. **Dataset builder first.** Open `jjp_h3_dataset.ipynb` in Kaggle, Accelerator = **None**,
   Internet **ON**, and run the code cell. It prints the Dataset URL when the upload is confirmed.
2. **Attach it.** In `jjp_h3_runner.ipynb`: *Add Input → Your Datasets → jjp-h3-models-…*.
3. **Runner.** Accelerator = **GPU T4 ×2**, Internet **ON**, then run the cells top to bottom.
   The models cell finds the weights under `/kaggle/input` at any depth, verifies size and
   SHA-256, and links them into `ComfyUI/models/…`.
4. **Canvas.** The canvases are installed into `ComfyUI/user/default/workflows/` and mirrored
   to `/kaggle/working/jjp-h3/canvases/`. The tunnel URL opens them in the browser.

If a file is not attached — or an attached copy fails its size or SHA-256 check — the runner
downloads that file from its pinned source itself (verified resumable download), smallest first,
after checking the session has room for it. Set `DOWNLOAD_MISSING = False` in the models cell to
use only the attached Dataset. All 19 sources were checked anonymously reachable (HTTP 200,
exact pinned sizes), so no Hugging Face token is needed.

## The two T4s share the workload

`WORKER_COUNT = 2` starts **two independent ComfyUI processes**, one per GPU:

- worker A → `CUDA_VISIBLE_DEVICES=0`, port 8188, own `output/`, `input/`, `user/`, `temp/`
- worker B → `CUDA_VISIBLE_DEVICES=1`, port 8189, own `output/`, `input/`, `user/`, `temp/`

They are *not* a VRAM pool — each T4 gets its own model copy and its own 16 GB. The dispatcher
picks the worker with the shorter queue (the server's own queue **plus** the jobs this
dispatcher already sent), so shots land on both cards. Each worker gets its own Cloudflare
quick tunnel so you can open both UIs.

> The plan says to prove one worker first and only then add the second. That is the default:
> set `WORKER_COUNT = 1` in the workers cell for the first repeatable render, then flip it to 2.

## The canvases

| Canvas | Nodes / links | Route |
|---|---|---|
| `canvases/jjp_h3_union_pose.json` | 39 / 40, 1 SDPose subgraph | Union ControlNet 1.0/2.0 + SDPose skeleton control (official Comfy-Org template, re-pinned) |
| `canvases/jjp_h3_union_depth.json` | 38 / 39, 0 subgraphs | Union ControlNet with the **Blockout depth pass** as the control video (no pose extraction) |
| `canvases/jjp_h3_pi_speed.json` | 25 / 32, 2 subgraphs | **pi-H3** 1.5 / DWD fast route (fewer steps, `pi-Flow` scheduler) |

All three validate: no dangling links, no orphan outputs, every node type resolved to
`comfy-core` or a named pack, and each converts to an API prompt.
Run `python validate_canvases.py` to check them yourself.

## Every node is installed

| Pack | Pin | What it adds |
|---|---|---|
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | `v0.45.6` | core, `MiniMaxH3*` nodes, `SDPose*`, `RTDETR_detect`, `GetVideoComponents`, `ResolutionSelector`, `ComfySwitchNode`, `ComfyMathExpression`, `BlockSparseAttention` |
| [ComfyUI-piflow](https://github.com/Lakonik/ComfyUI-piflow) | `f259c78d494b16536626617104383ec0d88c0960` | `pi-Flow Scheduler`, `pi-Flow Sampler`, `DWD Decode`, `ModelSamplingPiFlow`, `Load pi-Flow Model` |
| [ComfyUI-H3-Text-Encoders](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders) | `1a7a299df73b823d09d5430fa398bdd5dad85605` | Plato's Key loader (`models/clip_projections/`) |

Each pack is fetched by **pinned commit**; if `git` is blocked the runner falls back to the
matching `codeload` tarball (tags, branches and commit ids are all tried). Every pack's own
requirements are installed one package at a time so a single bad dependency is named instead of
aborting the cell. The workers cell then asks each live ComfyUI for `/object_info` and reports
any node type the canvases need that the server does not have.

## Every model is pinned

19 files, 84.16 GiB, every one pinned to a repository revision with its real SHA-256.
The builder takes profiles so you do not have to download the world:

| Profile | Files | Size | What it is for |
|---|---|---|---|
| `core` | 8 | 62.63 GiB | H3 video/image-to-video, reference-to-video, turbo 4-step, Union ControlNet 1.0, Qwen3-VL 32B encoder, audio + video VAE |
| `pose` | 2 | 1.90 GiB | SDPose wholebody + RT-DETR (skeleton control) |
| `union2` | 1 | 4.22 GiB | Union ControlNet **2.0** |
| `speed` | 3 | 23.61 GiB | pi-H3 2-step and 4-step DWD adapters |
| `encoder` | 3 | 9.75 GiB | Plato's Key (2 LoRAs) + Qwen3.5 9B encoder |
| `camera` | 4 | 3.40 GiB | camera-motion LoRA, 4-NFE LoRA, 360° orbit LoRA |

`PROFILES = ['core', 'pose', 'camera', 'encoder', 'speed', 'union2']` in the dataset notebook
selects what to ship. The full set is 84.16 GiB — inside Kaggle's 200 GB per-dataset limit.

Sources: `Comfy-Org/MiniMax-H3`, `Comfy-Org/SDPose`, `Comfy-Org/Qwen3.5`, `Lakonik/pi-H3`,
`Alissonerdx/TE-PK-Minimax-H3`, `Jojocodex/minimax-h3-Camera-Motion-lora`,
`pdmd2026/pdmd_4NFE_lora`, `pablodawson/MiniMax-H3-360-Orbit-LoRA`.

## The builder is safe to re-run

- stages into `/kaggle/temp` first, then `/tmp`, then `/kaggle/working`, and **checks free space
  at runtime** before every download (needs `peak file + 4 GiB` headroom)
- reuses files you already attached as Inputs instead of downloading them again
- downloads **one file at a time** into a temp dir, verifies the SHA-256, then moves it into place
- writes `manifest.json` (asset → repo, revision, bytes, sha256) and uploads it with the weights
- writes `dataset-upload.json` only after the Dataset is confirmed — a failed upload never leaves
  a receipt that looks like success
- creates a **private** Dataset; the URL is printed when it is done

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `This Kaggle session has no outbound internet` | Kaggle's Internet toggle is off (the notebook editor defaults to off) | Accelerator → GPU T4 ×2 → **Internet: ON** → accept the terms (weekly quota) |
| `Could not resolve host: github.com` | git/DNS blocked | the preflight names it; the tarball fallback covers blocked git |
| `no outbound internet` before the models cell | same | fix the toggle, then re-run |
| `No Cloudflare link yet: quick tunnels are rate limited from Kaggle (HTTP 429)` | Kaggle's shared IPs are rate-limited for quick tunnels | the cell retries with backoff and keeps a background loop running; ComfyUI stays up on `127.0.0.1:8188` |
| `node type X does not exist` | a node pack failed to install | the workers cell prints the import failure from `comfyui.log`; the offending pack and its requirements are named |
| `Download checksum mismatch` | a truncated download | delete that file from the cache and re-run the builder; it re-downloads only that file |

## Licences (from the plan)

- **MiniMax H3** excludes the US, EU, UK and South Korea. South Africa is **not** excluded.
  Commercial use is allowed; over **US$20M** annual revenue needs written authorisation, and
  products must display "MiniMax H3".
- **Plato's Key** (`encoder` profile) is optional — the core route uses the Qwen3-VL encoder.
- **Movavi** is the edit/master step in the plan and has its own edition and watermark rules.
- Model licences travel with the weights; the manifest records the source repo and revision for
  every file so each one can be checked.

## Repository layout

```
jjp_h3_dataset.ipynb        the dataset builder
jjp_h3_runner.ipynb         the runner
jjp_h3_bootstrap.py         the runner as one script (generated)
kit/                        the builder runtime (assets.json + the upload code)
canvases/                   the three ComfyUI canvases + node_requirements.json
build_catalogue.py          rebuilds kit/assets.json from the Hugging Face API
build_canvases.py           rebuilds the canvases
validate_canvases.py        validates structure, links, node types, API conversion
build_jjp_h3_*.py           the notebook generators
```

Everything in this repository is generated by the scripts above; the notebooks are built from
them so the shipped files and the sources cannot drift.
