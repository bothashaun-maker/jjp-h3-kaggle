"""Build the JJP H3 model catalogue: every file the production plan needs.

Each entry is pinned to a Hugging Face repo + revision, with the exact byte count and
the real SHA-256 (LFS oid) read from the Hugging Face paths-info API. Nothing here is
estimated.

Profiles let the builder ship one Dataset per need:
  core    ComfyUI-native H3 (Ref2VA + FL2VA), the Union v1 patch, the Qwen text
          encoder, both VAEs and the two turbo LoRAs
  pose    SDPose whole-body extractor + RT-DETR person detector
  union2  the Union 2.0 patch (8 conditions, ~13.5 GB branch in bf16)
  speed   pi-H3 1.5 2-step and 4-step DWD adapters (int8 convrot)
  encoder Plato's Key: Qwen 3.5 9B int8 + the pre-calibrated PK vision key + ridge key
  camera  the JJP camera/orbit LoRAs and the PDMD four-step LoRA
"""
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'kit' / 'assets.json'

# (comfy_folder, filename, repo, revision, path_in_repo, profiles, note)
ASSETS = [
    # --- core: the ComfyUI-native H3 stack -----------------------------------
    ('diffusion_models', 'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors',
     ['core'], 'Ref2VA transformer: text + reference image/video/audio (identity control).'),
    ('diffusion_models', 'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors',
     ['core', 'speed'], 'FL2VA transformer: first + last frame (camera and pose shots).'),
    ('model_patches', 'minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors',
     ['core'], 'Fun ControlNet Union v1: Canny / Depth / HED / MLSD / Pose + inpaint.'),
    ('text_encoders', 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
     ['core'], 'Native H3 text encoder (32B Qwen3-VL, nvfp4/awq).'),
    ('vae', 'minimax_h3_video_vae_int8_convrot.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'vae/minimax_h3_video_vae_int8_convrot.safetensors',
     ['core'], 'Video VAE (also encodes the control frames).'),
    ('vae', 'minimax_h3_audio_vae_fp32.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'vae/minimax_h3_audio_vae_fp32.safetensors',
     ['core'], 'Audio VAE.'),
    ('loras', 'minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors',
     ['core'], 'Lightning LoRA: 4-step turbo for Ref2VA.'),
    ('loras', 'minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
     ['core', 'camera'], 'Lightning LoRA: 4-step turbo for FL2VA at 768p.'),

    # --- pose: SDPose whole-body + person detector ----------------------------
    ('checkpoints', 'sdpose_wholebody_fp16.safetensors',
     'Comfy-Org/SDPose', 'main', 'checkpoints/sdpose_wholebody_fp16.safetensors',
     ['pose'], 'SDPose whole-body keypoint extractor (pose control).'),
    ('diffusion_models', 'rt_detr_v4-x-hgnet_fp16.safetensors',
     'Comfy-Org/SDPose', 'main', 'diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors',
     ['pose'], 'RT-DETR person detector used by the SDPose subgraph.'),

    # --- union2: the 2.0 ControlNet patch -------------------------------------
    ('model_patches', 'minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors',
     'Comfy-Org/MiniMax-H3', 'main', 'model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors',
     ['union2'], 'Fun ControlNet Union 2.0: eight conditions, post-norm inpaint metadata.'),

    # --- speed: pi-H3 1.5 DWD adapters ----------------------------------------
    ('loras', 'pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors',
     'Lakonik/pi-H3', 'main', 'pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors',
     ['speed'], 'pi-H3 1.5: 2-step DWD adapter (audition path).'),
    ('loras', 'pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors',
     'Lakonik/pi-H3', 'main', 'pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors',
     ['speed'], 'pi-H3 1.5: 4-step DWD adapter (preferred quality path).'),

    # --- encoder: Plato's Key ---------------------------------------------------
    ('text_encoders', 'qwen3.5_9b_int8_convrot.safetensors',
     'Comfy-Org/Qwen3.5', 'main', 'text_encoders/qwen3.5_9b_int8_convrot.safetensors',
     ['encoder'], 'Plato\'s Key donor encoder: Qwen 3.5 9B int8 convrot.'),
    ('clip_projections', 'minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors',
     'Alissonerdx/TE-PK-Minimax-H3', 'main', 'qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors',
     ['encoder'], 'Pre-calibrated Plato\'s Key, vision tower variant (recommended).'),
    ('clip_projections', 'minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors',
     'Alissonerdx/TE-PK-Minimax-H3', 'main', 'qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors',
     ['encoder'], 'Zero-train Plato\'s Key (ridge) alternative for the A/B test.'),

    # --- camera: the JJP camera and orbit LoRAs ---------------------------------
    ('loras', 'camera_motion_h3_lora_v1_3000_pruned.safetensors',
     'Jojocodex/minimax-h3-Camera-Motion-lora', 'fac88d6196ca84f3cee014ec79c71dc73572ab0a',
     'camera_motion_h3_lora_v1_3000_pruned.safetensors',
     ['camera'], 'Camera-motion LoRA (Blockout camera path).'),
    ('loras', 'minimax_h3_flf2v_lora_v1.safetensors',
     'pablodawson/MiniMax-H3-360-Orbit-LoRA', '5ddbc2dbbe95edbbdaf5017c3e934b1d01791697',
     'minimax_h3_flf2v_lora_v1.safetensors',
     ['camera'], '360 orbit LoRA.'),
    ('loras', 'lora_model_0.safetensors',
     'pdmd2026/pdmd_4NFE_lora', '9913253b4cee1702671c38637bf3941e1de489f5', 'lora_model_0.safetensors',
     ['camera'], 'PDMD four-step adapter (the AIQuest camera baseline).'),
]

PROFILES = {
    'core': 'ComfyUI-native H3: Ref2VA + FL2VA, Union v1 patch, native Qwen encoder, both VAEs, turbo LoRAs.',
    'pose': 'SDPose whole-body extractor + RT-DETR detector (Pose Control).',
    'union2': 'Fun ControlNet Union 2.0 patch (eight conditions, post-norm inpaint).',
    'speed': 'pi-H3 1.5 2-step and 4-step DWD adapters for the audition path.',
    'encoder': "Plato's Key: Qwen 3.5 9B int8 donor + the pre-calibrated PK vision key + ridge key.",
    'camera': 'JJP camera/orbit LoRAs and the PDMD four-step adapter.',
}


def paths_info(repo, revision, paths):
    url = f'https://huggingface.co/api/models/{repo}/paths-info/{revision}'
    body = json.dumps({'paths': paths}).encode()
    request = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return {entry['path']: entry for entry in json.loads(response.read())}


def main():
    by_repo = {}
    for folder, name, repo, revision, path, profiles, note in ASSETS:
        by_repo.setdefault((repo, revision), []).append((folder, name, path, profiles, note))

    assets = []
    for (repo, revision), items in by_repo.items():
        info = paths_info(repo, revision, [item[2] for item in items])
        for folder, name, path, profiles, note in items:
            entry = info.get(path)
            if entry is None:
                raise SystemExit(f'not in {repo}@{revision}: {path}')
            lfs = entry.get('lfs') or {}
            sha = lfs.get('oid')
            size = lfs.get('size') or entry.get('size')
            if not sha or not size:
                raise SystemExit(f'no sha256/size for {repo}:{path}')
            assets.append({
                'name': name,
                'file': folder + '/' + name,
                'bytes': size,
                'sha256': sha,
                'source': f'https://huggingface.co/{repo}/resolve/{revision}/{path}',
                'repo': repo,
                'revision': revision,
                'path_in_repo': path,
                'comfy_folder': folder,
                'profiles': profiles,
                'note': note,
            })

    assets.sort(key=lambda asset: (asset['profiles'][0], asset['file']))
    catalogue = {
        'schema': 2,
        'application': 'JJP H3 - MiniMax H3 production plan (native / pi-H3 / Plato\'s Key / ControlNet Union)',
        'profiles': PROFILES,
        'assets': assets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(catalogue, indent=2), encoding='utf-8')

    total = sum(asset['bytes'] for asset in assets)
    print(f'wrote {OUT} ({OUT.stat().st_size} bytes)')
    print(f'{len(assets)} files, {total:,} bytes = {total/1024**3:.2f} GiB')
    for profile in PROFILES:
        chosen = [asset for asset in assets if profile in asset['profiles']]
        size = sum(asset['bytes'] for asset in chosen)
        print(f'  {profile:8s} {len(chosen):2d} files  {size:>14,} B  {size/1024**3:6.2f} GiB')
    print(f'  {"ALL":8s} {len(assets):2d} files  {total:>14,} B  {total/1024**3:6.2f} GiB')


if __name__ == '__main__':
    main()
