"""Validate the three JJP H3 canvases: structure, links, node types, API conversion."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANVASES = HERE / 'canvases'

CORE_TYPES = set(json.loads((CANVASES / 'node_requirements.json').read_text(encoding='utf-8'))
                 ['jjp_h3_union_pose.json']['types'])


def link_rows(graph):
    rows = []
    for link in graph['links']:
        if isinstance(link, dict):
            rows.append((link['id'], link['origin_id'], link['origin_slot'],
                         link['target_id'], link['target_slot'], link['type']))
        else:
            rows.append(tuple(link))
    return rows


def check_graph(name, graph, expect_subgraphs):
    problems = []
    nodes = {node['id']: node for node in graph['nodes']}
    rows = link_rows(graph)
    link_ids = {row[0] for row in rows}

    for row in rows:
        if row[1] not in nodes:
            problems.append(f'link {row[0]} comes from missing node {row[1]}')
        if row[3] not in nodes:
            problems.append(f'link {row[0]} goes to missing node {row[3]}')

    for node in graph['nodes']:
        for entry in node.get('inputs', []) or []:
            link = entry.get('link')
            if link is not None and link not in link_ids:
                problems.append(f"node {node['id']} input {entry['name']} points at unknown link {link}")
        for output in node.get('outputs', []) or []:
            for link in output.get('links') or []:
                if link not in link_ids:
                    problems.append(f"node {node['id']} output {output['name']} lists unknown link {link}")

    subgraphs = graph.get('definitions', {}).get('subgraphs', {}) or {}
    instances = [node for node in graph['nodes'] if node.get('type') in (
        subgraphs.keys() if isinstance(subgraphs, dict) else
        [entry.get('id') for entry in subgraphs])]
    if bool(subgraphs) != expect_subgraphs:
        problems.append(f'subgraph definitions: expected {expect_subgraphs}, found {len(subgraphs)}')
    if expect_subgraphs and not instances:
        problems.append('the subgraph definition has no instance node')

    print(f'--- {name}: {len(graph["nodes"])} nodes, {len(rows)} links, '
          f'{len(subgraphs)} subgraph definition(s), {len(instances)} instance(s)')
    if problems:
        for problem in problems:
            print('    PROBLEM:', problem)
    else:
        print('    structure: OK (no dangling links, no orphan outputs)')
    return problems, instances


def to_api_prompt(graph, skip_types=()):
    """Convert a UI canvas to ComfyUI's API format.

    Uses widgets_values_named for the widget inputs and the link table for the linked
    inputs. Canvases saved without widgets_values_named (older templates) need the live
    /object_info map to name their widget values; the runner does that.
    """
    nodes = {node['id']: node for node in graph['nodes']}
    rows = {row[0]: row for row in link_rows(graph)}
    prompt = {}
    unnamed = []
    for node in graph['nodes']:
        if node.get('type') in skip_types:
            continue
        inputs = {}
        for entry in node.get('inputs', []) or []:
            link = entry.get('link')
            if link is None:
                continue
            row = rows.get(link)
            if row is None:
                continue
            inputs[entry['name']] = [str(row[1]), row[2]]
        named = node.get('widgets_values_named')
        if named:
            for name, value in named.items():
                inputs[name] = value
        elif node.get('widgets_values'):
            unnamed.append(node['type'])
        prompt[str(node['id'])] = {'class_type': node['type'], 'inputs': inputs}
    return prompt, sorted(set(unnamed))


def main():
    requirements = json.loads((CANVASES / 'node_requirements.json').read_text(encoding='utf-8'))
    failures = 0

    for name, expect_subgraphs in (('jjp_h3_union_pose.json', True),
                                   ('jjp_h3_union_depth.json', False),
                                   ('jjp_h3_pi_speed.json', True)):
        graph = json.loads((CANVASES / name).read_text(encoding='utf-8'))
        nodes = {str(node['id']) for node in graph['nodes']}
        problems, instances = check_graph(name, graph, expect_subgraphs)
        failures += len(problems)

        unknown = requirements[name]['unknown']
        print('    node types:', len(requirements[name]['types']),
              '| unknown:', unknown if unknown else 'none')
        if unknown:
            failures += len(unknown)

        prompt, unnamed = to_api_prompt(graph, skip_types={'MarkdownNote'})
        print(f'    API prompt: {len(prompt)} entries')
        if unnamed:
            print('    nodes needing the live /object_info widget map:', ', '.join(unnamed))
        for node_id, entry in list(prompt.items())[:3]:
            print(f'       {node_id}: {entry["class_type"]} <- {json.dumps(entry["inputs"])[:110]}')

        # every link value must point at a node that exists in the graph
        for node_id, entry in prompt.items():
            for name_, value in entry['inputs'].items():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                    if value[0] not in nodes:
                        print(f'    PROBLEM: {node_id}.{name_} points at {value[0]} which is not a node')
                        failures += 1

    print()
    print('FAILURES:', failures)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
