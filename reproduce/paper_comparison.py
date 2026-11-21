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

"""End-to-end comparison: original system legend and curve labels, current evidence."""
import csv
import json
from pathlib import Path
from paper_sources import read_text
from paper_configs import _factor, _number, encode, palette_key, row_tuple, tex_tuple

BUDGET_COLORS = ('palBlue', 'palGreen', 'palOrange', 'palGold!85!black', 'palPurple', 'palTeal')


def palette_series(view):
    if 'series' in view and 'budgets_mib' not in view:
        return [dict(entry) for entry in view['series']]
    return [{'budget_mib': budget} for budget in view['budgets_mib']]


def palette_budget_legend(colors, label):
    dots = ''.join(
        rf'\filldraw[fill={color},draw=white,line width=0.3pt] ({0.14*i+0.05:.2f}cm,0cm) circle (1.45pt);'
        for i, color in enumerate(colors)
    )
    return [
        r'\addlegendimage{legend image code/.code={'+dots+'}}',
        rf'\addlegendentry{{{label}}}',
    ]


def generate_comparison(view, rows, artifacts, out, write_csv, frontier, select, macro, timing_config):
    def tex(name, lines):
        (out/(name+'.tex')).write_text('\n'.join(lines)+'\n')
    lines=[];styles=[];budget_colors=[];selected_alpha=[]
    series = palette_series(view)
    base_filters = view.get('filters', {})
    for i, entry in enumerate(series):
        budget = entry['budget_mib']
        rs=select(rows['msmarco_tasb','palette'],{**base_filters, **entry})
        selected_alpha.extend(r["alpha"] for r in rs)
        fixed_index = 'code_bytes' in entry or isinstance(base_filters.get('code_bytes'), int)
        if fixed_index:
            if len({(r['K'], r['H']) for r in rs}) != 1:
                raise ValueError(f'Single-index curve at {entry} must fix K and H')
            curve = sorted(rs, key=lambda r: r['alpha'])
        else:
            curve = frontier(rs)
        name=f'palette_frontier_{i}'; color=f'paletteBudget{i}'
        write_csv(name+'.csv',curve)
        styles.append(rf'\colorlet{{{color}}}{{{BUDGET_COLORS[i % len(BUDGET_COLORS)]}}}')
        budget_colors.append(color)
        lines.append(rf'\addplot[comparison palette={color}] table[col sep=comma,x=comm_mib,y=accuracy] {{data/current/{name}.csv}};')
        if 'code_bytes' in entry:
            label_text = f"({_factor(budget)},\\thinspace {_number(entry['code_bytes'])})"
            if i == 0 and curve[0]['comm_mib'] < 0.3:
                anchor_row = curve[0]
                label_position = 'anchor=west,xshift=3pt'
            elif curve[0]['comm_mib'] < 0.6:
                anchor_row = curve[0]
                label_position = 'anchor=south east,xshift=-2pt,yshift=0.5pt'
            else:
                anchor_row = curve[min(2, len(curve) - 1)]
                label_position = 'anchor=south east,xshift=-1.5pt,yshift=1.0pt'
            write_csv(name+'_label.csv',[dict(anchor_row,label=encode([budget, entry['code_bytes']]))])
            lines.append(rf'\node[font=\fontsize{{6}}{{6.8}}\selectfont,text={color}!85!black,{label_position},inner sep=0.8pt] at (axis cs:{anchor_row["comm_mib"]:.8f},{anchor_row["accuracy"]:.8f}) {{{label_text}}};')
        else:
            label_position='anchor=north west,xshift=2.6pt,yshift=-2pt' if curve[0]['comm_mib']<0.5 else 'anchor=south east,xshift=11.5pt,yshift=11.5pt'
            write_csv(name+'_label.csv',[dict(curve[0],label=rf'{budget:g}\thinspace MiB')])
            lines.append(rf'\addplot[draw=none,mark=none,nodes near coords,point meta=explicit symbolic,every node near coord/.append style={{font=\tiny,text={color}!85!black,{label_position},inner sep=0.6pt}}] table[col sep=comma,x=comm_mib,y=accuracy,meta=label] {{data/current/{name}_label.csv}};')
    if not lines:raise ValueError('palette_frontier requires at least one budget')
    tex('palette_frontier_series',lines)
    tex('comparison_styles',styles)
    macro('FrontierBudgets',','.join(f"{entry['budget_mib']:g}" for entry in series))
    macro('FrontierAlphaMax',f'{max(selected_alpha):g}')
    if all('code_bytes' in entry for entry in series):
        legend = palette_budget_legend(budget_colors, r'\systemname{} $(\clientbudget, \codebytes)$')
    else:
        budget_labels = ', '.join(f"{entry['budget_mib']:g}" for entry in series)
        legend = palette_budget_legend(budget_colors, rf'\systemname{{}} ({budget_labels} MiB)')
    lines=[]
    for system in view.get('related_work', ['amora','pacmann','tiptoe','carousel']):
        if system not in ('amora','pacmann','tiptoe','carousel'):
            raise ValueError(f'Unknown related-work series: {system}')
        if system=='carousel':
            source=json.loads(read_text(artifacts/'reported/carousel.json'))
            points=carousel_points(source,timing_config,'artifacts/reported/carousel.json')
            write_csv('baseline_carousel.csv',points)
            label='Carousel (GPU, reported)'
        else:
            # Baseline frontiers were already checked and generated from native
            # byte records joined to the matching offline accuracy report.
            with (out/f'baseline_{system}.csv').open() as f:
                points=list(csv.DictReader(f))
            if not points:raise ValueError(f'No baseline points: {system}')
            label=system.capitalize()
        lines += [rf'\addplot[comparison {system}] table[col sep=comma,x=comm_mib,y=accuracy] {{data/current/baseline_{system}.csv}};']
        legend += [rf'\addlegendimage{{comparison {system}}}',rf'\addlegendentry{{{label}}}']
    tex('comparison_baselines',lines)
    tex('comparison_legend',legend)


def carousel_points(source, timing_config, source_name):
    """Project reported component means, charging the evaluation keys per query."""
    metadata=source['timing']
    if metadata['statistic']!='mean' or metadata['mode'] not in ('cached diagonals', 'recomputed diagonals'):
        raise ValueError('Unexpected Carousel timing boundary')
    recurring_bytes=sum(source[k] for k in ('upload_mb','download_mb','evaluation_keys_mb'))*1e6
    points=[]
    for point in source['points']:
        processing=sum(point[k] for k in ('client_query_ms','server_ms','client_post_ms'))
        row=dict(system='carousel',accuracy=point['accuracy'],comm_mib=recurring_bytes/(1<<20),
                 projected_dim=point['projected_dim'],client_query_ms=point['client_query_ms'],
                 server_ms=point['server_ms'],client_post_ms=point['client_post_ms'],processing_ms=processing,
                 evidence='reported',timing_statistic=metadata['statistic'],timing_queries=metadata['queries'],
                 server_hardware=metadata['server_hardware'],client_hardware=metadata['client_hardware'].replace(',', ';'),
                 source=source_name,source_pdf_sha256=source['pdf_sha256'])
        for profile in ('wan','lan'):
            network=timing_config[profile]
            row[profile+'_ms']=processing+metadata['online_rounds']*network['rtt_ms']+8*recurring_bytes/(1000*network['bandwidth_mbps'])
        points.append(row)
    return points


def write_evaluation_examples(view, examples, carousel, out, macro, tex):
    """Keep the SIFT scale table and the quoted values tied to selected rows."""
    from paper_timing import prose, timing_prose, timing_text

    macro('EvalMarcoTarget', f"{view['msmarco_target']:g}")
    for key, row in examples['msmarco'].items():
        prefix = 'EvalMarco' + key
        macro(prefix + 'Budget', f"{row['budget_mib']:g}")
        macro(prefix + 'CodeBytes', f"{row['code_bytes']:g}")
        macro(prefix + 'Curve', tex_tuple([_factor(row['budget_mib']), _number(row['code_bytes'])]))
        macro(prefix + 'Config', row_tuple(row))
        macro(prefix + 'Comm', prose(row['comm_mib']))
        macro(prefix + 'Wan', timing_prose(row, 'wan_ms'))
        if row.get('t1_timing_available') and row.get('t1_wan_ms') is not None:
            macro(prefix + 'WanSingle', prose(row['t1_wan_ms']))
    small, large = examples['msmarco'].get('Small'), examples['msmarco'].get('Large')
    if small and large:
        macro('EvalMarcoCommRatio', f"{small['comm_mib'] / large['comm_mib']:.0f}")
        macro('EvalMarcoBudgetRatio', f"{large['budget_mib'] / small['budget_mib']:g}")
        macro('EvalMarcoCentroidRatio', f"{large['K'] / small['K']:.1f}")
        macro('EvalMarcoAlphaRatio', f"{small['alpha'] / large['alpha']:g}")
    if 'msmarco_saturation' in examples:
        sat = examples['msmarco_saturation']
        macro('EvalMarcoSatBudget', f"{sat['budget_mib']:g}")
        macro('EvalMarcoSatCodeBytes', f"{sat['code_bytes']:g}")
        macro('EvalMarcoSatCurve', tex_tuple([_factor(sat['budget_mib']), _number(sat['code_bytes'])]))
        macro('EvalMarcoSatMax', prose(sat['accuracy']))

    macro('EvalSiftTarget', f"{view['sift_target']:g}")
    macro('SiftFrontierAlphaMax', f"{view['sift_frontier_alpha_max']:g}")
    names = {'palette': r'\systemname{}', 'palette2': r'\systemnametwo{}', 'amora': 'Amora', 'pacmann': 'Pacmann'}
    lines = []
    for dataset, points in examples['sift'].items():
        lines.append(rf'\multicolumn{{7}}{{@{{}}l}}{{\textit{{{dataset}}}}} \\')
        for system, row in points.items():
            lines.append(' & '.join([
                names[system], row_tuple(row), f"{row['accuracy']:.2f}",
                f"{row['comm_mib']:,.2f}", f"{row['state_mib']:,.2f}",
                timing_text(row, 'processing_ms'), timing_text(row, 'wan_ms'),
            ]) + r' \\')
        lines.append(r'\midrule')
    reported = ' & '.join([
        r'Carousel$^{*}$', '---', f"{carousel['accuracy']:.2f}", f"{carousel['comm_mib']:.2f}", f"{carousel['state_mib']:g}",
        f"{carousel['processing_ms']:,.1f}", f"{carousel['wan_ms']:,.1f}",
    ]) + r' \\'
    tex('sift_scaling_table', [
        r'\begin{tabular}{llrrrrr}', r'\toprule',
        r'System & Configuration & \shortstack{R@10\\(\%)} & \shortstack{Comm.\\(MiB)}'
        r' & \shortstack{State\\(MiB)} & \shortstack{Comp.\\(ms)} & \shortstack{WAN\\(ms)} \\',
        r'\midrule', *lines[:-1], reported, r'\bottomrule', r'\end{tabular}',
    ])

    for dataset, prefix in [('SIFT1M', 'EvalSiftSmall'), ('SIFT100M', 'EvalSiftLarge')]:
        row = examples['sift'][dataset]['palette']
        macro(prefix + 'Comm', prose(row['comm_mib']))
        macro(prefix + 'State', prose(row['state_mib']))
        macro(prefix + 'Processing', timing_prose(row, 'processing_ms'))
        two = examples['sift'][dataset]['palette2']
        macro(prefix + 'TwoComm', prose(two['comm_mib']))
        macro(prefix + 'TwoState', prose(two['state_mib']))
        macro(prefix + 'TwoRecall', f"{two['accuracy']:.2f}")
        macro(prefix + 'TwoProcessing', timing_prose(two, 'processing_ms'))
        macro(prefix + 'TwoWan', timing_prose(two, 'wan_ms'))
        macro(prefix + 'Wan', timing_prose(row, 'wan_ms'))
    largest = examples['sift']['SIFT100M']
    macro('EvalSiftLargeRecall', f"{largest['palette']['accuracy']:.2f}")
    macro('EvalSiftLargeAmoraProcessing', timing_prose(largest['amora'], 'processing_ms'))

    (out/'evaluation_selections.json').write_text(json.dumps(examples, indent=2) + '\n')


def write_operating_points(view, examples, matched, pairs, hop_costs, tex):
    """Map every configuration tuple the paper quotes to its index geometry."""
    corpora = {'msmarco_tasb': 'MS MARCO', 'sift1m_k100': 'SIFT1M', 'sift10m_k100': 'SIFT10M',
               'sift100m_k100': 'SIFT100M'}
    quoted = [m['match'] for m in matched if m['match']['system'] == 'palette']
    quoted += list(examples['msmarco'].values())
    quoted += [point for series in hop_costs for point in series['points']]
    quoted += [points[system] for points in examples['sift'].values() for system in ('palette', 'palette2')]
    order = list(corpora)

    def table(system, fields):
        unique = {(row['dataset'], palette_key(row)): row for row in quoted if row['system'] == system}
        rows, previous = [], None
        for (dataset, _), row in sorted(unique.items(), key=lambda item: (order.index(item[0][0]), item[0][1])):
            if previous not in (None, dataset):
                rows.append(r'\addlinespace[2pt]')
            rows.append(' & '.join([corpora[dataset] if dataset != previous else '', row_tuple(row)]
                                   + [f"{row[field]:,}" for field in fields]) + r' \\')
            previous = dataset
        return rows

    tex('evaluation_operating_points', [
        r'\begin{tabular}{llrrr}', r'\toprule',
        r'Corpus & $(\Gamma,B,\alpha)$ & $K$ & $P$ & $H$ \\',
        r'\midrule', *table('palette', ('K', 'P', 'H')), r'\bottomrule', r'\end{tabular}',
    ])
    tex('evaluation_operating_points_two', [
        r'\begin{tabular}{llrrrrrr}', r'\toprule',
        r'Corpus & $(\Gamma,B_2,\alpha_1,\alpha_2)$ & $K_1$ & $P_1$ & $H_1$ & $K_2$ & $P_2$ & $H_2$ \\',
        r'\midrule', *table('palette2', ('K', 'P', 'H', 'K2', 'P2', 'H2')), r'\bottomrule', r'\end{tabular}',
    ])


def carousel_sift100m(timing_config):
    source = Path(__file__).with_name('carousel_sift100m.json')
    reported = json.loads(source.read_text())
    row, = carousel_points(reported, timing_config, 'scripts/' + source.name)
    retained = reported['retained_client_state_bytes']
    if retained < 0:
        raise ValueError('Carousel retained client state must be nonnegative')
    row.update(client_state_bytes=retained, state_mib=retained / (1 << 20))
    return row


def generate_sift_frontiers(config, rows, baselines, carousel, write_csv, frontier, select, tex):
    """One communication panel and one native-profile WAN panel per SIFT size."""
    from paper_story_views import logarithmic_limits
    from paper_timing import timing_at

    datasets = {'sift1m_k100': 'SIFT1M', 'sift10m_k100': 'SIFT10M', 'sift100m_k100': 'SIFT100M'}
    budget_map = config['evaluation']['sift_frontier_budgets_mib']
    threads = config['timing']['palette_threads']
    colors = BUDGET_COLORS[:3]
    panels = []
    write_csv('sift_carousel.csv', [carousel])
    for field, suffix in [('comm_mib', 'comm'), ('wan_ms', 'wan')]:
        for i, (dataset, title) in enumerate(datasets.items()):
            budgets = budget_map[title]
            curves = []
            for system in ('amora', 'pacmann'):
                points = frontier([p for p in baselines[dataset] if p['system'] == system], field)
                curves.append((system, f'comparison {system}', points))
            for color, budget in zip(colors, budgets, strict=True):
                filters = {'budget_mib': budget, 'alpha': {'max': config['evaluation']['sift_frontier_alpha_max']}}
                points = select(rows[dataset, 'palette'], filters)
                if field == 'wan_ms':
                    points = [timing_at(p, threads) for p in points if p[f't{threads}_timing_available']]
                curves.append((f'palette_{budget:g}', f'comparison palette={color}', frontier(points, field)))
            values = [p[field] for _, _, curve in curves for p in curve]
            if i == 2:
                values.append(carousel[field])
            xmin, xmax = logarithmic_limits(values)
            extra = r',ylabel={Recall@10 (\%)}' if i == 0 else ''
            if field == 'comm_mib':
                title += ' (' + '/'.join(f'{budget:g}' for budget in budgets) + ' MiB)'
                extra += f',title={{{title}}}'
                if i == 0:
                    extra += ',legend to name=siftfrontierlegend,legend columns=-1'
            xlabel = r'Communication (MiB/query)' if field == 'comm_mib' else r'WAN latency (ms)'
            panels.append(rf'\nextgroupplot[xmin={xmin:.8g},xmax={xmax:.8g},xlabel={{{xlabel}}}{extra}]')
            for name, style, points in curves:
                stem = f'sift_frontier_{i}_{suffix}_{name}'
                write_csv(stem + '.csv', points)
                panels.append(rf'\addplot[{style}] table[col sep=comma,x={field},y=accuracy] {{data/current/{stem}.csv}};')
            if i == 2:
                panels.append(rf'\addplot[comparison carousel,only marks] table[col sep=comma,x={field},y=accuracy] {{data/current/sift_carousel.csv}};')
            panels.append(r'\draw[better arrow] (rel axis cs:0.93,0.10) -- node[better label] {better} (rel axis cs:0.75,0.34);')
            if field == 'comm_mib' and i == 0:
                panels.extend(palette_budget_legend(colors, r'\systemname{}'))
                panels.extend([
                    r'\addlegendimage{comparison amora}', r'\addlegendentry{Amora}',
                    r'\addlegendimage{comparison pacmann}', r'\addlegendentry{Pacmann}',
                    r'\addlegendimage{comparison carousel,only marks,draw=none}', r'\addlegendentry{Carousel (GPU, reported)}',
                ])
    tex('sift_frontier_panels', panels)
