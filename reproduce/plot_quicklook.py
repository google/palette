#!/usr/bin/env python3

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

"""Quick-look matplotlib renderings of the paper's main evaluation figures.

Run from the repository root after generating the data:

    python3 reproduce/plot_quicklook.py [--data-dir reproduce/data] [--output-dir reproduce/plots]

Reads only the generated CSVs (and the view selections in current/selections.json) and writes
one PNG per figure. These are previews for checking the data, not the typeset figures: styling,
labels, and annotations are simplified. Needs matplotlib (a project dependency; use the project
environment, e.g. `uv run --no-sync python reproduce/plot_quicklook.py`).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BUDGET_COLORS = ('tab:blue', 'tab:green', 'tab:orange')
BASELINES = {'tiptoe': ('Tiptoe', 'tab:gray', 'v'), 'pacmann': ('Pacmann', 'tab:purple', 's'),
             'amora': ('Amora', 'tab:brown', 'D'), 'carousel': ('Carousel (GPU, reported)', 'black', 'x')}
SYSTEMS = {'palette': ('Palette', 'tab:blue', 'o'), 'palette2': ('Palette²', 'tab:red', 's')}


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def column(table, name):
    return [float(r[name]) for r in table]


def curve(ax, table, x, label, color, marker, step=False, **style):
    if not table:
        return
    xs, ys = column(table, x), column(table, 'accuracy')
    if step:
        ax.step(xs, ys, where='post', color=color, label=label, **style)
        ax.plot(xs, ys, linestyle='none', marker=marker, color=color, markersize=4)
    else:
        ax.plot(xs, ys, marker=marker, color=color, label=label, markersize=4, **style)


def save(fig, out, name):
    path = out / f'{name}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', metadata={'Software': None})
    plt.close(fig)
    print(path)


def end_to_end(cur, out, views):
    """Communication and WAN latency at 1 and 32 server threads (end-to-end comparison)."""
    series = views['palette_frontier']['series']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    panels = [('comm_mib', 'Communication (MiB/query)', 'palette_frontier_{i}.csv', ''),
              ('wan_ms', 'WAN latency (ms), 1 server thread', 'palette_t1_wan_{i}.csv', '_t1_wan'),
              ('wan_ms', 'WAN latency (ms), 32 server threads', 'palette_t32_wan_{i}.csv', '_t32_wan')]
    for ax, (x, xlabel, pattern, suffix) in zip(axes, panels, strict=True):
        for i, entry in enumerate(series):
            label = f"Palette ({entry['budget_mib']:g} MiB, {entry['code_bytes']} B)"
            curve(ax, rows(cur / pattern.format(i=i)), x, label, BUDGET_COLORS[i % 3], 'o')
        for system, (label, color, marker) in BASELINES.items():
            name = 'baseline_carousel.csv' if system == 'carousel' else f'baseline_{system}{suffix}.csv'
            if system == 'carousel' and suffix == '_t1_wan':
                continue
            if (cur / name).exists():
                curve(ax, rows(cur / name), x, label, color, marker, step=system != 'carousel')
        ax.set_xscale('log')
        ax.set_xlabel(xlabel)
        ax.grid(True, which='both', alpha=0.3)
    axes[0].set_ylabel('MRR@100 (%)')
    handles = {h.get_label(): h for ax in axes for h in ax.get_lines() if not h.get_label().startswith('_')}
    fig.legend(handles.values(), handles.keys(), loc='upper center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.12))
    fig.suptitle('MS MARCO end-to-end comparison', y=1.16)
    save(fig, out, 'end_to_end_pareto')


def palette2_compare(cur, out, views):
    """Equal-budget communication frontiers and the Palette/Palette² crossover accuracy."""
    budget = views['story_figures']['compare']['budget_mib']
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for system, (label, color, marker) in SYSTEMS.items():
        curve(a, rows(cur / f'story_front_{system}.csv'), 'comm_mib', label, color, marker, step=True)
    a.set_xscale('log')
    a.set_xlabel('Communication (MiB/query)')
    a.set_ylabel('MRR@100 (%)')
    a.set_title(f'(a) Frontiers at {budget:g} MiB of client state')
    cross = rows(cur / 'story_crossover.csv')
    caps = column(cross, 'state_cap_mib')
    b.plot(caps, column(cross, 'comm'), marker='o', label='Communication')
    b.plot(caps, column(cross, 'wan'), marker='s', label='WAN latency')
    b.set_xscale('log', base=2)
    b.set_xlabel('Client-state cap (MiB)')
    b.set_ylabel('Crossover MRR@100 (%)')
    b.set_title('(b) Accuracy above which Palette² is cheaper')
    for ax in (a, b):
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, out, 'palette2_compare')


def head_to_head(cur, out, views):
    """Stacked WAN latency components at matched accuracy and equal server threads."""
    stages = [('stage_client_ms', 'Client'), ('stage_server_ms', 'Server'),
              ('stage_transfer_ms', 'Transfer'), ('stage_rtt_ms', 'RTT')]
    systems = views['baseline_systems']
    fig, axes = plt.subplots(1, len(systems), figsize=(4 * len(systems), 3.8))
    for ax, system in zip(axes, systems, strict=True):
        table = rows(cur / f'matched_{system}.csv')
        names = [BASELINES[system][0], 'Palette']
        bottom = [0.0] * len(table)
        for field, label in stages:
            values = column(table, field)
            ax.bar(names, values, bottom=bottom, label=label)
            bottom = [x + y for x, y in zip(bottom, values, strict=True)]
        for i, r in enumerate(table):
            ax.annotate(f"{float(r['wan_ms']):,.0f} ms\n{float(r['accuracy']):.2f}%\n{float(r['comm_mib']):.2f} MiB",
                        (i, bottom[i]), ha='center', va='bottom', fontsize=7)
        ax.set_title(f"{BASELINES[system][0]}: {table[0]['threads']} thread(s)")
        ax.set_ylim(0, max(bottom) * 1.35)
        ax.set_ylabel('WAN latency (ms)')
    axes[0].legend(fontsize=8)
    save(fig, out, 'baseline_comparison')


def code_width(cur, out, views):
    """MRR@100 against logical payload for each OPQ code width at a fixed client budget."""
    fig, ax = plt.subplots(figsize=(5, 3.8))
    curve(ax, rows(cur / 'code_width_frontier.csv'), 'payload_mib', 'Frontier', 'lightgray', None,
          step=True, linewidth=4)
    for i, width in enumerate(views['code_width']['code_bytes']):
        curve(ax, rows(cur / f'code_width_b{width}.csv'), 'payload_mib', f'OPQ {width} B', BUDGET_COLORS[i % 3], 'o')
    ax.set_xscale('log')
    ax.set_xlabel('Payload (MiB/query)')
    ax.set_ylabel('MRR@100 (%)')
    ax.set_title(f"MS MARCO at {views['code_width']['budget_mib']:g} MiB of client state")
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, out, 'code_width_payload')


def intro_teaser(cur, out, views):
    """SIFT systems at the common recall target: communication, WAN latency, and client state."""
    table = rows(cur / 'intro_teaser.csv') + rows(cur / 'sift_carousel.csv')
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for r in table:
        label, color, marker = (SYSTEMS.get(r['system']) or BASELINES[r['system']])
        state = float(r['state_mib'])
        ax.scatter(float(r['comm_mib']), float(r['wan_ms']) / 1000, s=20 + 4 * state ** 0.5,
                   color=color, marker=marker, alpha=0.7, label=label)
        ax.annotate(f'{state:,.3g} MiB state', (float(r['comm_mib']), float(r['wan_ms']) / 1000),
                    fontsize=7, xytext=(4, 4), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Communication (MiB/query)')
    ax.set_ylabel('WAN latency (s)')
    ax.set_title(f"{views['intro_teaser']['dataset']} at >= {views['evaluation']['sift_target']:g}% Recall@10")
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, out, 'intro_teaser')


def pir_comparison(data, out, views):
    """Modeled PIR communication relative to fetched payload, and the lowest protocol per round."""
    protocols = rows(data / 'pir_comparison_protocols.csv')
    rounds = rows(data / 'pir_comparison_rounds.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for r in protocols:
        pos, p50 = float(r['pos']), float(r['p50'])
        color = 'tab:red' if r['kind'] == 'ours' else 'tab:blue'
        a.plot([p50 - float(r['wminus']), p50 + float(r['wplus'])], [pos, pos], color=color, linewidth=1)
        a.plot([p50 - float(r['bminus']), p50 + float(r['bplus'])], [pos, pos], color=color, linewidth=6, alpha=0.5)
        a.plot(p50, pos, 'k|', markersize=10)
    a.set_yticks([float(r['pos']) for r in protocols], [r['label'] for r in protocols], fontsize=8)
    a.invert_yaxis()
    a.set_xscale('log')
    a.set_xlabel('Total communication / fetched payload')
    a.set_title('(a) Quartiles and range over all rounds')
    for winner in sorted({r['winner'] for r in rounds}):
        chosen = [r for r in rounds if r['winner'] == winner]
        b.scatter(column(chosen, 'M'), column(chosen, 'payload'), s=8, label=f'{winner} ({len(chosen)})')
    b.set_xscale('log')
    b.set_yscale('log')
    b.set_xlabel('Rows per table M')
    b.set_ylabel('Fetched payload (MiB)')
    b.set_title('(b) Lowest-communication protocol per round shape')
    b.legend(fontsize=8)
    for ax in (a, b):
        ax.grid(True, which='both', alpha=0.3)
    save(fig, out, 'pir_comparison')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=HERE / 'data')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'plots')
    args = parser.parse_args(argv)
    data, out = args.data_dir.resolve(), args.output_dir.resolve()
    cur = data / 'current'
    views = json.loads((cur / 'selections.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    for figure in (intro_teaser, end_to_end, palette2_compare, head_to_head, code_width):
        figure(cur, out, views)
    pir_comparison(data, out, views)


if __name__ == '__main__':
    main()
