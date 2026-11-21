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

"""Display selections and TeX values derived from canonical artifact rows."""
import json
import math
import re
from paper_sources import read_text, track

COLORS = ('palBlue', 'palGreen', 'palOrange', 'palGold!85!black', 'black')
MARKS = ('*', 'square*', 'diamond*', 'triangle*', 'o')
WIDTH_STYLES = {48: 'code48', 96: 'code96', 192: 'code192'}


def select(rows, filters):
    """Exact scalar/list filters or inclusive {min,max} ranges; reject typos."""
    if not rows:
        raise ValueError('Cannot select from an empty source')
    unknown = set(filters) - set(rows[0])
    if unknown:
        raise ValueError(f'Unknown filters: {sorted(unknown)}')
    def matches(row):
        for key, wanted in filters.items():
            actual = row.get(key, '')
            if isinstance(wanted, dict):
                if set(wanted) - {'min', 'max'}:
                    raise ValueError(f'Invalid range for {key}: {wanted}')
                if actual == '' or not wanted.get('min', -math.inf) <= actual <= wanted.get('max', math.inf):
                    return False
            elif isinstance(wanted, list):
                if actual not in wanted:
                    return False
            elif actual != wanted:
                return False
        return True
    result = [r for r in rows if matches(r)]
    if not result:
        raise ValueError(f'No complete points match {filters}')
    return result


def plot(file, x, style):
    return rf'\addplot[{style}] table[col sep=comma,x={x},y=accuracy] {{data/current/{file}.csv}};'



def generate_intro_teaser(view, examples, carousel, write_csv, tex, macro):
    """Reuse the common-target SIFT selections in the introduction."""
    names = {'palette': r'\systemname{}', 'palette2': r'\systemnametwo{}',
             'amora': 'Amora', 'pacmann': 'Pacmann', 'carousel': 'Carousel'}
    styles = {'palette': 'comparison palette=palBlue',
              'palette2': 'comparison palette=palRose,mark=square*',
              'amora': 'comparison amora', 'pacmann': 'comparison pacmann'}
    systems = view['systems']
    if not systems or len(systems) != len(set(systems)) or set(systems) - set(names):
        raise ValueError('The introduction teaser needs distinct supported systems')
    include_carousel = 'carousel' in systems
    if include_carousel and view['dataset'] != 'SIFT100M':
        raise ValueError('The reported Carousel teaser reference is for SIFT100M')
    native_systems = [system for system in systems if system != 'carousel']
    if not native_systems:
        raise ValueError('The introduction teaser needs native state/latency points')
    selected = examples['sift'][view['dataset']]
    points = [selected[system] for system in native_systems]
    if any(not isinstance(row['wan_ms'], (int, float)) or row['wan_ms'] <= 0
           or row['state_mib'] <= 0 for row in points):
        raise ValueError('Introduction teaser points need measured timing and positive state')
    fields = ('system', 'dataset', 'accuracy', 'comm_mib', 'state_mib', 'wan_ms', 'threads')
    write_csv('intro_teaser.csv', [{key: row[key] for key in fields} for row in points])
    macro('TeaserDataset', view['dataset'])
    thread_groups = {}
    for system, row in zip(native_systems, points, strict=True):
        thread_groups.setdefault(row['threads'], []).append(system)
    threads = max(thread_groups, key=lambda count: len(thread_groups[count]))
    thread_note = f'{threads:g}'
    exceptions = [f'{names[system]}: {count:g}'
                  for count, group in thread_groups.items() if count != threads
                  for system in group]
    if exceptions:
        thread_note += ' (' + '; '.join(exceptions) + ')'
    macro('TeaserThreadCounts', thread_note)
    titles = {'SIFT1M': '1 million vectors', 'SIFT10M': '10 million vectors',
              'SIFT100M': '100 million vectors'}
    macro('TeaserTitle', titles[view['dataset']])
    lines = []
    anchors = {'amora': ('east', '-4pt', '-2pt'),
               'pacmann': ('east', '-4pt', '1pt')}
    for system, row in zip(native_systems, points, strict=True):
        anchor, xshift, yshift = anchors.get(system, ('south west', '3pt', '3pt'))
        label = names[system] + r'\\' + f"{row['comm_mib']:.3g} MiB"
        options = (f"only marks,{styles[system]},mark size=2.2pt,"
                   f"discard if not={{system}}{{{system}}},nodes near coords={{{label}}},"
                   f"every node near coord/.append style={{font=\\scriptsize,text=black,align=left,"
                   f"anchor={anchor},xshift={xshift},yshift={yshift}}}")
        lines.append(r'\addplot[' + options + r'] table[col sep=comma,x=state_mib,y expr=\thisrow{wan_ms}/1000] {data/current/intro_teaser.csv};')
    tex('intro_teaser_series', lines)
    reference = []
    if include_carousel:
        reference = [
            r'\pgfplotsextra{',
            rf'\coordinate (teaserCarouselY) at (axis cs:1,{carousel["wan_ms"]/1000:.8f});',
            r'\draw[palGray,densely dashed,line width=0.65pt] '
            r'(current axis.west |- teaserCarouselY) -- (current axis.center |- teaserCarouselY);',
            r'\node[font=\scriptsize,text=palGray,anchor=south west,inner sep=1pt] '
            r'at ([xshift=2pt,yshift=2pt]current axis.west |- teaserCarouselY) '
            rf'{{Carousel (GPU), {carousel["comm_mib"]:.3g} MiB}};',
            r'}',
        ]
    tex('intro_teaser_reference', reference)
    macro('TeaserReferenceCaption', r'Carousel uses reported GPU processing times~\cite{sohaib2026carousel}.' if include_carousel else '')


def generate_views(config, rows, pairs, matched, artifacts, out, write_csv, frontier, evaluation, sift_baselines):
    macros = {}
    def macro(name, value):
        macros['paper'+name] = str(value)
    def tex(name, lines):
        (out / (name+'.tex')).write_text('\n'.join(lines)+'\n')
    cw = config['code_width']
    rs = select(rows['msmarco_tasb', 'palette'], cw)
    macro('CodeBudget', f"{cw['budget_mib']:g}")
    write_csv('code_width_frontier.csv', frontier(rs, 'payload_mib'))
    lines = [plot('code_width_frontier', 'payload_mib', 'black!18,line width=3pt,mark=none'), r'\addlegendentry{Frontier}']
    for i, width in enumerate(sorted({r['code_bytes'] for r in rs})):
        name = f'code_width_b{width}'
        curve = select(rs, {'code_bytes': width})
        if len({(r['K'],r['H']) for r in curve}) != 1:
            raise ValueError(f'Code-width curve {width} must fix K and H')
        write_csv(name+'.csv', sorted(curve, key=lambda r: r['alpha']))
        style = WIDTH_STYLES.get(width, f'{COLORS[i%5]},mark={MARKS[i%5]}')
        lines += [plot(name, 'payload_mib', style), rf'\addlegendentry{{OPQ ${width}$~B}}']
    tex('code_width_series', lines)

    from paper_comparison import (generate_comparison, write_evaluation_examples, write_operating_points,
                                  generate_sift_frontiers, carousel_sift100m)
    from paper_timing import prose
    generate_comparison(config['palette_frontier'], rows, artifacts, out, write_csv, frontier, select, macro, config['timing'])
    carousel = carousel_sift100m(config['timing'])
    write_evaluation_examples(config['evaluation'], evaluation, carousel, out, macro, tex)
    generate_intro_teaser(config['intro_teaser'], evaluation, carousel, write_csv, tex, macro)
    generate_sift_frontiers(config, rows, sift_baselines, carousel, write_csv, frontier, select, tex)

    lines = []
    if len(config['corpus_scale']) != 3:
        raise ValueError('The corpus-scale layout requires three panels')
    for i, view in enumerate(config['corpus_scale']):
        ds, budget = view['dataset'], view['budget_mib']
        name = {'sift1m_k100':'SIFT1M','sift10m_k100':'SIFT10M','sift100m_k100':'SIFT100M'}[ds]
        extra = ',legend to name=scalefrontlegend,legend columns=2' if i == 0 else ''
        lines += [rf'\nextgroupplot[title={{{name}: {budget:g} MiB}}{extra}]']
        for system, style, label in [('palette','sys palette',r'\systemname{}'),('palette2','sys palette2',r'\systemnametwo{}')]:
            rs = select(rows[ds,system], {**view.get('filters',{}), 'budget_mib': budget})
            name = f'corpus_{i}_{system}'
            write_csv(name+'.csv', frontier(rs))
            lines += [plot(name,'comm_mib',style)]
            if i == 0:lines += [rf'\addlegendentry{{{label}}}']
        lines += [r'\draw[better arrow] (rel axis cs:0.93,0.10) -- node[better label] {better} (rel axis cs:0.75,0.34);']
    tex('corpus_panels', lines)

    # The same selected rows supply tables and numbers quoted in the prose.
    for pair in pairs:
        ident = pair['id']
        if not re.fullmatch('[A-Za-z]+', ident):
            raise ValueError('Headline ids must contain only ASCII letters')
        macro(ident+'Budget', f"{pair['budget_mib']:g}")
        macro(ident+'Reduction', f"{pair['ratio']:.2f}")
        for system, suffix in [('palette','One'),('palette2','Two')]:
            point=pair[system]
            macro(ident+suffix+'Accuracy', f"{point['accuracy']:.2f}")
            for key, field in [('Comm','comm_mib'),('State','state_mib')]:
                macro(ident+suffix+key, prose(point[field]))
    for match in matched:
        baseline, point = match['baseline'], match['match']
        ident = baseline['system'].capitalize()
        if point['system'] == 'palette':
            from paper_configs import row_tuple
            macro(ident+'OneConfig', row_tuple(point))
            for key, field in [('Clusters','K'),('Probes','P'),('Capacity','H')]:
                macro(ident+'One'+key, f"{point[field]:,}".replace(',', '{,}'))
        for prefix, row in [('Base',baseline),('One' if point['system']=='palette' else 'Two',point)]:
            macro(ident+prefix+'Accuracy', f"{row['accuracy']:.2f}")
            for key, field in [('Comm','comm_mib'),('State','state_mib')]:
                macro(ident+prefix+key, prose(row[field]))
    for system, name in [('palette','OneCount'),('palette2','TwoCount')]:
        macro(name, f"{sum(len(rs) for (ds,s),rs in rows.items() if s==system):,}".replace(',',r'{,}'))
    import csv
    infeasible=0
    for ds,s in rows:
        if s=='palette2':
            with track(artifacts/ds/'palette2/offline/palette2_payload.csv').open() as f:
                infeasible+=sum(r['status']!='complete' for r in csv.DictReader(f))
    macro('IncompleteCount',infeasible)
    from paper_timing_views import generate_timing_views
    generate_timing_views(config, rows, pairs, matched, out, write_csv, frontier, select, macro)
    from paper_story_views import generate_story_views
    story = generate_story_views(config, rows, artifacts, out, write_csv, frontier, select, macro)
    write_operating_points(config['evaluation'], evaluation, matched, pairs, story['compare']['anchors'], tex)
    from paper_evidence import add_evidence
    add_evidence(artifacts, out, macro)
    from paper_evidence import add_prose_numbers
    add_prose_numbers(artifacts, out, macro, rows, matched, evaluation, config)
    tex('numbers',[rf'\newcommand{{\{key}}}{{{value}}}' for key,value in sorted(macros.items())])
    (out/'selections.json').write_text(json.dumps(config,indent=2)+'\n')
