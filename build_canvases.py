"""Build the JJP H3 ComfyUI canvases.

Three canvases, all pinned to an upstream commit:

  jjp_h3_union_pose.json   the official Comfy-Org "MiniMax H3 Fun ControlNet Union"
                            template (Pose Control, with the built-in SDPose subgraph)
  jjp_h3_union_depth.json  the same graph rewired for the JJP Blockout depth route:
                            the SDPose subgraph is replaced by a direct control-video
                            input, which also makes the graph API-submittable
  jjp_h3_pi_speed.json     pi-H3 1.5 DWD (2-step / 4-step) from the ComfyUI-piFlow pack

Also writes node_requirements.json: every node type each canvas needs and where it
comes from (ComfyUI core, the pi-Flow pack, the Plato's Key pack), so the runner can
verify the install instead of assuming it.
"""
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'canvases'

TEMPLATES_COMMIT = '332f91f2ffd7a22f69fe3fd253d3c9244e905d83'
PIFLOW_COMMIT = 'f259c78d494b16536626617104383ec0d88c0960'

SOURCES = {
    'union': f'https://raw.githubusercontent.com/Comfy-Org/workflow_templates/{TEMPLATES_COMMIT}/templates/video_minimax_h3_fun_controlnet_union.json',
    'pi': f'https://raw.githubusercontent.com/Lakonik/ComfyUI-piflow/{PIFLOW_COMMIT}/workflows/pi-H3-1_5-DWD.json',
}

# Node types that are part of ComfyUI core (verified against the v0.45.0 source tree).
CORE_TYPES = {
    'BasicGuider', 'BasicScheduler', 'CLIPLoader', 'ComfyMathExpression', 'ComfySwitchNode',
    'CreateVideo', 'GetImageSize', 'GetVideoComponents', 'KSamplerSelect', 'LoadImage',
    'LoadVideo', 'LoraLoaderModelOnly', 'MarkdownNote', 'MiniMaxH3FunControlNetApply',
    'MiniMaxH3ImageToVideo', 'MiniMaxH3ReferenceToVideo', 'MiniMaxH3SigmaShift',
    'ModelPatchLoader', 'PreviewImage', 'PrimitiveBoolean', 'PrimitiveFloat', 'PrimitiveInt',
    'PrimitiveStringMultiline', 'RandomNoise', 'ResolutionSelector', 'SamplerCustomAdvanced',
    'SaveVideo', 'UNETLoader', 'VAEDecode', 'VAEDecodeAudio', 'VAELoader', 'Video Slice',
    'BlockSparseAttention', 'ImageScale', 'CheckpointLoaderSimple', 'RTDETR_detect',
    'SDPoseKeypointExtractor', 'SDPoseDrawKeypoints', 'ResizeImageMaskNode',
}

# Node types supplied by the custom node packs the runner installs.
PACK_TYPES = {
    'Lakonik/ComfyUI-piflow': {
        'pi-Flow Scheduler', 'DWD Decode', 'Load pi-Flow Model', 'Load LakonLab Adapter',
        'ModelSamplingPiFlow', 'pi-Flow Sampler', 'Load pi-Flow Model (GGUF)',
        'Load AsymFlow Model', 'AsymFlux2Scheduler', 'Oklab Color Encoder', 'Pixel Preview',
        'Clamp Denoised',
    },
    'alisson-anjos/ComfyUI-H3-Text-Encoders': {
        "Plato's Key Patch CLIP", 'PlatosKeyPatchCLIP', 'PlatosKeyHFTextEncoderLoader',
        'PlatosKeyCalibrateCLIP', "Plato's Key Load Any HF Text Encoder (H3)",
    },
}

# Types that only exist in the ComfyUI frontend (never a server node).
FRONTEND_ONLY = {'MarkdownNote', 'Reroute', 'GetNode', 'SetNode'}


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'jjp-h3-builder'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def node_types(graph):
    """Every node type in the graph, including inside subgraphs."""
    types = set()
    for node in graph.get('nodes', []):
        types.add(node.get('type'))
    raw = graph.get('definitions', {}).get('subgraphs', {})
    entries = raw.values() if isinstance(raw, dict) else raw
    for subgraph in entries:
        for node in subgraph.get('nodes', []):
            types.add(node.get('type'))
    return types


def classify(types, subgraph_ids=()):
    result = {}
    for kind in types:
        if kind in FRONTEND_ONLY:
            result[kind] = 'frontend-only'
            continue
        if kind in subgraph_ids:
            # an instance node is typed with the id of its subgraph definition
            result[kind] = 'subgraph'
            continue
        owner = None
        for pack, members in PACK_TYPES.items():
            if kind in members:
                owner = pack
                break
        if owner is None and kind in CORE_TYPES:
            result[kind] = 'comfy-core'
        elif owner:
            result[kind] = owner
        else:
            result[kind] = 'UNKNOWN'
    return result


def subgraph_ids(graph):
    """The subgraph definitions are a list in some templates and a dict in others."""
    raw = graph.get('definitions', {}).get('subgraphs', {})
    if isinstance(raw, dict):
        return {entry.get('id', key): key for key, entry in raw.items()}
    return {entry.get('id'): index for index, entry in enumerate(raw)}


def build_depth_variant(pose_graph):
    """Rewire the pose chain for the JJP Blockout depth route.

    The official canvas is:
        LoadVideo -> Video Slice -> SDPose subgraph -> PreviewImage -> Apply.control_video
    The depth route replaces the skeleton extraction with the depth pass itself:
        LoadVideo -> Video Slice -> GetVideoComponents.images -> PreviewImage -> Apply.control_video
    The subgraph instance and its definition are removed, which also leaves a graph with
    no subgraph instances, so it can be converted to an API prompt.
    """
    graph = json.loads(json.dumps(pose_graph))
    ids = subgraph_ids(graph)
    instances = [node for node in graph['nodes'] if node.get('type') in ids]
    if len(instances) != 1:
        raise SystemExit(f'expected exactly one subgraph instance, found {len(instances)}')
    instance = instances[0]
    by_type = {}
    for node in graph['nodes']:
        by_type.setdefault(node['type'], []).append(node)

    loader = by_type['LoadVideo'][0]
    preview = by_type['PreviewImage'][0]
    components = by_type['GetVideoComponents'][0]
    apply_node = by_type['MiniMaxH3FunControlNetApply'][0]
    slice_node = by_type['Video Slice'][0]

    # 1. the control video is the Blockout depth pass, not the dancer footage
    loader['widgets_values'] = ['jjp_depth_pass.mp4', 'image']
    loader['widgets_values_named'] = {'file': 'jjp_depth_pass.mp4', 'upload': 'image'}

    # 2. cut the subgraph instance out of the chain (both its incoming and outgoing links)
    removed_links = {link[0] for link in graph['links']
                     if link[1] == instance['id'] or link[3] == instance['id']}
    graph['links'] = [link for link in graph['links']
                      if link[1] != instance['id'] and link[3] != instance['id']]
    graph['nodes'] = [node for node in graph['nodes'] if node['id'] != instance['id']]
    for node in graph['nodes']:
        for output in node.get('outputs', []) or []:
            if output.get('links'):
                output['links'] = [link for link in output['links'] if link not in removed_links]

    # 3. the frames of the control video feed the preview and the control input
    new_link = max(link[0] for link in graph['links']) + 1
    graph['links'].append([new_link, components['id'], 0, preview['id'], 0, 'IMAGE'])
    preview['inputs'] = [entry for entry in preview.get('inputs', [])]
    for entry in preview['inputs']:
        if entry['name'] == 'images':
            entry['link'] = new_link
    preview['outputs'] = preview.get('outputs') or [{'name': 'images', 'type': 'IMAGE', 'links': []}]
    preview['outputs'][0]['links'] = [link[0] for link in graph['links'] if link[1] == preview['id']]

    # 4. drop the subgraph definition
    graph.setdefault('definitions', {})
    graph['definitions'].pop('subgraphs', None)
    graph['last_node_id'] = max(node['id'] for node in graph['nodes'])
    graph['last_link_id'] = max(link[0] for link in graph['links'])

    graph['extra'] = dict(graph.get('extra', {}))
    graph['extra']['jjp_h3'] = {
        'route': 'depth-control',
        'control_video': 'jjp_depth_pass.mp4 (the Blockout depth export, 24 fps)',
        'note': 'The SDPose subgraph was replaced by the control video frames, so this graph '
                'takes a depth pass directly and has no subgraph instances (it can be sent as '
                'an API prompt). For Pose Control use jjp_h3_union_pose.json, or pre-extract '
                'the skeleton video and feed that file here instead.',
    }
    return graph


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pose = json.loads(fetch(SOURCES['union']).decode('utf-8'))
    pi = json.loads(fetch(SOURCES['pi']).decode('utf-8'))
    depth = build_depth_variant(pose)

    canvases = {
        'jjp_h3_union_pose.json': pose,
        'jjp_h3_union_depth.json': depth,
        'jjp_h3_pi_speed.json': pi,
    }
    requirements = {}
    for name, graph in canvases.items():
        (OUT / name).write_text(json.dumps(graph, indent=2), encoding='utf-8')
        classified = classify(node_types(graph), set(subgraph_ids(graph)))
        requirements[name] = {
            'nodes': len(graph.get('nodes', [])),
            'links': len(graph.get('links', [])),
            'subgraphs': list(subgraph_ids(graph)),
            'types': classified,
            'unknown': sorted(kind for kind, owner in classified.items() if owner == 'UNKNOWN'),
        }
        print(f'{name:26s} {len(graph.get("nodes", [])):3d} nodes  {len(graph.get("links", [])):3d} links  '
              f'subgraphs={len(requirements[name]["subgraphs"])}')
        if requirements[name]['unknown']:
            print('   UNKNOWN node types:', requirements[name]['unknown'])

    (OUT / 'node_requirements.json').write_text(json.dumps(requirements, indent=2), encoding='utf-8')
    print('wrote', OUT / 'node_requirements.json')


if __name__ == '__main__':
    main()
