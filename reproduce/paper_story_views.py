# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate Palette/Palette² tradeoff figures from canonical measured points.

Equal-state frontiers, crossover accuracy across state caps, and ablation slices
answer separate questions. Every threshold selection retains its achieved accuracy and
source row in story_selections.json; no interpolation is used.
"""
import csv
import json
import math
from pathlib import Path

from paper_sources import track
from paper_timing import prose, timing_at

MIB = 1 << 20
SYSTEMS = (
    ('palette', 'sys palette', r'\systemname{}'),
    ('palette2', 'sys palette2', r'\systemnametwo{}'),
)


def minimum_cost(points, target, cost="comm_mib"):
    """Choose a sampled configuration meeting an accuracy threshold."""
    feasible = [p for p in points if p['accuracy'] >= target]
    return min(feasible, key=lambda p: (p[cost], p['state_mib'], -p['accuracy'])) if feasible else None


def logarithmic_limits(values):
    """Pad selected data by four percent of its logarithmic span on each side."""
    lower, upper = min(values), max(values)
    if not 0 < lower <= upper or not math.isfinite(upper):
        raise ValueError('Logarithmic plot limits require finite positive data')
    padding = max(math.log(upper / lower), math.log(1.1)) * 0.04
    return lower * math.exp(-padding), upper * math.exp(padding)


STYLES = ('palBlue,mark=*', 'palGreen,mark=square*', 'palOrange,mark=diamond*,mark size=1.75pt')


def crossover_accuracy(palette_points, palette2_points, metric, grid_step=0.1):
    """Find the accuracy target above which Palette² has lower cost than Palette.

    Evaluates minimum cost on a 0.1-point accuracy grid over targets reachable by
    both designs. Where discrete frontier staircases re-cross, returns the midpoint
    of the first and last sign flip alongside the flip list.
    """
    low = math.ceil(min(min(p['accuracy'] for p in palette_points),
                        min(p['accuracy'] for p in palette2_points)) * 10)
    high = math.floor(min(max(p['accuracy'] for p in palette_points),
                          max(p['accuracy'] for p in palette2_points)) * 10)
    signs = []
    for step in range(low, high + 1):
        target = round(step * grid_step, 4)
        one = minimum_cost(palette_points, target, metric)
        two = minimum_cost(palette2_points, target, metric)
        if one is not None and two is not None:
            signs.append((round(step * grid_step, 1), two[metric] < one[metric]))
    if not signs or signs[0][1] or not signs[-1][1]:
        raise ValueError(f'Expected Palette lower at low accuracy and Palette² lower at high accuracy for {metric}')
    flips = [signs[i][0] for i in range(1, len(signs)) if signs[i][1] != signs[i - 1][1]]
    return 0.5 * (flips[0] + flips[-1]), flips


def generate_compare(view, rows, write_csv, frontier, select, macro, audit):
    """Generate Section 8.3 frontiers, state-budget crossovers, and prose anchors."""
    dataset = view['dataset']
    budget = view['budget_mib']
    caps = view['caps_mib']
    anchor_targets = view['anchor_targets']
    threads = view['threads']
    filters = view.get('filters', {})
    if dataset != 'msmarco_tasb' or len(anchor_targets) != 2 or len(caps) < 2:
        raise ValueError('The Section 8.3 comparison requires MS MARCO, two anchor targets, and state caps')

    macro('StoryHopBudget', f'{budget:g}')
    macro('StoryStateThreads', threads)

    sources = {s: select(rows[dataset, s], filters) for s, _, _ in SYSTEMS}
    timed = {s: [timing_at(p, threads) for p in points if p.get(f't{threads}_timing_available')]
             for s, points in sources.items()}

    # 1. Communication frontiers at the nominal state budget (panel a).
    audit['compare'] = {'frontiers': {}, 'crossovers': [], 'anchors': []}
    for system, _, _ in SYSTEMS:
        exact = select(sources[system], {'budget_mib': budget})
        curve = frontier(exact, 'comm_mib')
        write_csv(f'story_front_{system}.csv', curve)
        audit['compare']['frontiers'][system] = curve

    # 2. Crossover accuracy across Palette state-budget caps (panel b).
    cross_rows = []
    cross_by_cap = {}
    for cap in caps:
        limit = round(cap * MIB)
        comm_pts = {s: [p for p in pts if p['client_state_bytes'] <= limit] for s, pts in sources.items()}
        wan_pts = {s: [p for p in pts if p['client_state_bytes'] <= limit] for s, pts in timed.items()}
        if any(not pts for pts in comm_pts.values()) or any(not pts for pts in wan_pts.values()):
            raise ValueError(f'Empty state-cap selection at {cap} MiB')
        comm_cross, comm_flips = crossover_accuracy(comm_pts['palette'], comm_pts['palette2'], 'comm_mib')
        wan_cross, wan_flips = crossover_accuracy(wan_pts['palette'], wan_pts['palette2'], 'wan_ms')
        p_max = max(p['accuracy'] for p in comm_pts['palette'])
        p2_max = max(p['accuracy'] for p in comm_pts['palette2'])
        cross_by_cap[cap] = (comm_cross, wan_cross)
        cross_rows.append({
            'state_cap_mib': f'{cap:g}',
            'comm': f'{comm_cross:.2f}',
            'wan': f'{wan_cross:.2f}',
            'palette_max': f'{p_max:.4f}',
            'palette2_max': f'{p2_max:.4f}',
        })
        audit['compare']['crossovers'].append({
            'state_cap_mib': cap,
            'comm': round(comm_cross, 4),
            'wan': round(wan_cross, 4),
            'comm_flips': comm_flips,
            'wan_flips': wan_flips,
            'palette_max': p_max,
            'palette2_max': p2_max,
        })
    write_csv('story_crossover.csv', cross_rows)

    smallest_cap, largest_cap = min(caps), max(caps)
    if budget not in cross_by_cap:
        raise ValueError(f'Nominal hop budget {budget} MiB must appear in caps_mib')
    macro('StoryCrossCommOne', round(cross_by_cap[smallest_cap][0]))
    macro('StoryCrossCommFour', round(cross_by_cap[budget][0]))
    macro('StoryCrossCommLarge', round(cross_by_cap[largest_cap][0]))
    macro('StoryCrossWanFour', round(cross_by_cap[budget][1]))

    # 3. Low- and high-accuracy prose anchors on the nominal-budget indexes.
    for tag, target in zip(('Low', 'High'), anchor_targets, strict=True):
        chosen = []
        for system, _, _ in SYSTEMS:
            exact = select(sources[system], {'budget_mib': budget})
            point = minimum_cost(exact, target, 'comm_mib')
            if point is None:
                raise ValueError(f'No anchor point: {system}/{budget}/{target}')
            chosen.append(point)
        one, two = chosen
        macro(f'StoryHop{tag}Target', f'{target:g}')
        macro(f'StoryHop{tag}OneComm', prose(one['comm_mib']))
        macro(f'StoryHop{tag}TwoComm', prose(two['comm_mib']))
        macro(f'StoryHop{tag}OneDownload', prose(float(one['download_bytes']) / MIB))
        macro(f'StoryHop{tag}TwoDownload', prose(float(two['download_bytes']) / MIB))
        macro(f'StoryHop{tag}TwoUpload', f"{float(two['upload_bytes']) / MIB:.2g}")
        if one.get('timing_available') and two.get('timing_available'):
            macro(f'StoryHop{tag}OneWan', prose(one['wan_ms']))
            macro(f'StoryHop{tag}TwoWan', prose(two['wan_ms']))
        audit['compare']['anchors'].append({'budget_mib': budget, 'target': target, 'points': chosen})


def generate_ablations(view, rows, artifacts, write_csv, select, macro, tex, audit):
    source = select(rows[view['dataset'], 'palette2'], view['filters'])
    probe, width = view['probes'], view['width']
    for name, value in [('ProbeBudget', view['filters']['budget_mib']), ('ProbeCell', view['filters']['H2']),
                        ('ProbeCode', probe['code_bytes']), ('WidthCoarseFactor', width['coarse_factor'])]:
        macro(name, f'{value:g}')
    audit['ablations'] = {'probes': [], 'width': []}
    relative, = {Path(p['source']).relative_to('artifacts') for p in source}
    with track(artifacts / relative).open(newline='') as stream:
        raw = list(csv.DictReader(stream))

    def series(kind, label, style, fixed, varied, expected, controls, x):
        points = sorted(select(source, {**fixed, varied: expected}), key=lambda p: p[varied])
        if [p[varied] for p in points] != sorted(expected) or len({tuple(p[k] for k in controls) for p in points}) != 1:
            raise ValueError(f'Unmatched Palette² ablation at {fixed}')
        points = [dict(p, hit_fraction=float(raw[p['source_line'] - 2]['P_hit']) / p['P2'])
                  for p in points]
        if any(not 0 < p['hit_fraction'] <= 1 for p in points):
            raise ValueError(f'Invalid fine-color hit fraction at {fixed}')
        name = f'palette2_{kind}_{len(audit["ablations"][kind])}'
        write_csv(name + '.csv', points)
        audit['ablations'][kind].append(dict(fixed=fixed, points=points))
        return [rf'\addplot[{style}] table[col sep=comma,x={x},y=accuracy] {{data/current/{name}.csv}};',
                rf'\addlegendentry{{{label}}}']

    macro('ProbeFineFactors', ','.join(f'{a2:g}' for a2 in probe['fine_factors']))
    lines = [r'\nextgroupplot[title={(a) Vary second-round probes},xlabel={Payload (MiB/query)},ylabel={MRR@100 (\%)},'
             r'xtick={0.3,0.5,1,2},xticklabels={0.3,0.5,1,2},enlarge x limits=0.10]']
    for a1, style in zip(probe['coarse_factors'], STYLES, strict=True):
        lines += series('probes', rf'$\candidatefactor_1={a1:g}$', style,
                        {'alpha': a1, 'code_bytes': probe['code_bytes']}, 'alpha2', probe['fine_factors'],
                        ('K', 'H', 'P', 'K2', 'H2', 'index_digest'), 'payload_mib')
    lines.append(r'\draw[better arrow] (rel axis cs:0.32,0.68) -- node[better label] {better} (rel axis cs:0.10,0.92);')
    tex('palette2_probe_series', lines)
    ticks = ','.join(f'{b:g}' for b in width['code_bytes'])
    lines = [rf'\nextgroupplot[title={{(b) Vary code width $\uparrow$}},xlabel={{Code width $B_2$ (bytes)}},'
             rf'xtick={{{ticks}}},xticklabels={{{ticks}}},enlarge x limits=0.10]']
    for a2, style in zip(width['fine_factors'], STYLES, strict=True):
        lines += series('width', rf'$\candidatefactor_2={a2:g}$', style,
                        {'alpha': width['coarse_factor'], 'alpha2': a2}, 'code_bytes', width['code_bytes'],
                        ('K', 'H', 'P', 'K2', 'H2', 'P2'), 'code_bytes')
    tex('palette2_width_series', lines)

    accuracies = [p['accuracy'] for plot in audit['ablations'].values() for series in plot for p in series['points']]
    macro('AblationYMin', f'{min(accuracies) - 0.6:.4f}')
    macro('AblationYMax', f'{max(accuracies) + 0.6:.4f}')
    probe_examples = audit['ablations']['probes'][1]['points']
    width_examples = audit['ablations']['width'][1]['points']
    macro('ProbeExampleCoarseFactor', f'{probe_examples[0]["alpha"]:g}')
    macro('ProbeRealColorFloor', math.floor(1000 * min(p['hit_fraction'] for s in audit['ablations']['probes'] for p in s['points'])) / 10)
    macro('WidthExampleFineFactor', f'{width_examples[0]["alpha2"]:g}')
    for label, low, high, field in [('Probe', probe_examples[0], probe_examples[-1], 'P2'),
                                    ('Width', width_examples[0], width_examples[1], 'code_bytes')]:
        for endpoint, point in [('Low', low), ('High', high)]:
            macro(label + endpoint + 'Value', point[field])
            macro(label + endpoint + 'Accuracy', f'{point["accuracy"]:.2f}')
            macro(label + endpoint + 'Payload', f'{point["payload_mib"]:.2f}')


def generate_story_views(config, rows, artifacts, out, write_csv, frontier, select, macro):
    settings = config['story_figures']
    audit = {'config': settings, 'regimes': []}

    def tex(name, lines):
        (out / (name + '.tex')).write_text('\n'.join(lines) + '\n')

    def plot(name, x, style):
        return rf'\addplot[{style}] table[col sep=comma,x={x},y=accuracy] {{data/current/{name}.csv}};'

    view = settings['regimes']
    dataset, budgets, threads = view['dataset'], view['budgets_mib'], view['threads']
    if dataset != 'msmarco_tasb' or len(budgets) != 3:
        raise ValueError('The regime figure requires three MS MARCO state budgets')
    macro('StoryRegimeBudgets', ', '.join(f'{g:g}' for g in budgets))
    macro('StoryRegimeThreads', threads)
    lines = []
    audit['plot_limits'] = {}
    for metric, suffix in [('comm_mib', 'comm'), ('wan_ms', 'wan')]:
        curves = {}
        for budget in budgets:
            for system, _, _ in SYSTEMS:
                points = select(rows[dataset, system], {**view.get('filters', {}), 'budget_mib': budget})
                if metric == 'wan_ms':
                    points = [timing_at(p, threads) for p in points if p.get(f't{threads}_timing_available')]
                if not points:
                    raise ValueError(f'No {suffix} regime data: {system}/{budget}/t{threads}')
                curves[budget, system] = frontier(points, metric)
        lower, upper = logarithmic_limits([p[metric] for curve in curves.values() for p in curve])
        audit['plot_limits']['regimes_' + suffix] = {'xmin': lower, 'xmax': upper}
        for i, budget in enumerate(budgets):
            title = rf'$\clientbudget={budget:g}$ MiB' if metric == 'comm_mib' else ''
            extra = ',legend to name=storyregimelegend,legend columns=2' if metric == 'comm_mib' and i == 0 else ''
            xlabel = r'Communication (MiB/query)' if metric == 'comm_mib' else r'WAN latency (ms)'
            ylabel = r',ylabel={MRR@100 (\%)}' if i == 0 else ''
            lines.append(rf'\nextgroupplot[xmin={lower:.12g},xmax={upper:.12g},enlarge x limits=false,title={{{title}}},xlabel={{{xlabel}}}{ylabel}{extra}]')
            for system, style, label in SYSTEMS:
                curve = curves[budget, system]
                name = f'story_regime_{suffix}_{i}_{system}'
                write_csv(name + '.csv', curve)
                lines.append(plot(name, metric, style))
                if metric == 'comm_mib' and i == 0:
                    lines.append(rf'\addlegendentry{{{label}}}')
                audit['regimes'].append({'system': system, 'budget_mib': budget, 'metric': metric, 'points': curve})
            lines.append(r'\draw[better arrow] (rel axis cs:0.93,0.10) -- node[better label] {better} (rel axis cs:0.75,0.34);')
    tex('story_regime_panels', lines)

    generate_compare(settings['compare'], rows, write_csv, frontier, select, macro, audit)
    generate_ablations(settings['ablations'], rows, artifacts, write_csv, select, macro, tex, audit)
    (out / 'story_selections.json').write_text(json.dumps(audit, indent=2) + '\n')
    return audit
