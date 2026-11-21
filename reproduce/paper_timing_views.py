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

"""Thread-matched comparison plots and quoted results from native records."""
import csv
import math
from paper_timing import timing_prose, timing_at, timing_rows
from paper_configs import row_tuple


def generate_timing_views(config, rows, pairs, matched, out, write_csv, frontier, select, macro):
    def tex(name, lines):
        (out / (name+'.tex')).write_text('\n'.join(lines)+'\n')
    timed = list(timing_rows([p for ps in rows.values() for p in ps]))
    for field, name in [('timed_queries','TimingQueries'),('warmup_queries','TimingWarmups'),('cpu_model','TimingCpu')]:
        values={p[field] for p in timed}
        if len(values)!=1:
            raise ValueError(f'Timing setup differs across Palette runs: {field}={values}')
        macro(name,next(iter(values)))
    macro('TimingCount',f'{len(timed):,}'.replace(',',r'{,}'))
    for system, label in [('palette','OneTimingCount'),('palette2','TwoTimingCount')]:
        macro(label,f"{sum(p['system']==system for p in timed):,}".replace(',',r'{,}'))
        for threads in (1,32):
            macro(label+('Single' if threads==1 else 'Multi'),f"{sum(p['system']==system and p['threads']==threads for p in timed):,}".replace(',',r'{,}'))
    settings=config['timing']
    macro('TimingThreads',settings['palette_threads'])
    macro('TimingWireLimit',f"{settings['max_wire_mib']:g}")
    for profile in ('wan','lan'):
        macro(profile.capitalize()+'Rtt',f"{settings[profile]['rtt_ms']:g}")
        macro(profile.capitalize()+'Gbps',f"{settings[profile]['bandwidth_mbps']/1000:g}")
    for system, threads in settings['baseline_threads'].items():
        macro(system.capitalize()+'Threads',threads)
    with (out/'baselines.csv').open() as f:
        baselines=list(csv.DictReader(f))
    for p in baselines:
        for field in ('accuracy','processing_ms','wan_ms','comm_mib','state_mib'):
            p[field]=float(p[field])
        p['threads']=int(p['threads'])
    # Restore the original communication / single-thread / multi-thread layout.
    # Each latency panel has its own frontier and uses only that thread profile.
    view=config['palette_frontier']
    for threads in (1,32):
        lines=[]
        for system in view['related_work']:
            if system=='carousel':
                if threads==32:
                    # This is the original GPU comparison in the parallel panel;
                    # reported means stay separate from the native CPU records.
                    lines.append(r'\addplot[comparison carousel] table[col sep=comma,x=wan_ms,y=accuracy] {data/current/baseline_carousel.csv};')
                continue
            available=[p for p in baselines if p['system']==system and p['threads']==threads]
            if not available:
                continue
            curve=frontier(available,'wan_ms')
            name=f'baseline_{system}_t{threads}_wan'
            write_csv(name+'.csv',curve)
            lines.append(rf'\addplot[comparison {system}] table[col sep=comma,x=wan_ms,y=accuracy] {{data/current/{name}.csv}};')
        from paper_comparison import palette_series
        base_filters = view.get('filters', {})
        for i, entry in enumerate(palette_series(view)):
            budget = entry['budget_mib']
            full = select(rows['msmarco_tasb','palette'],{**base_filters, **entry})
            available = [p for p in full if p[f't{threads}_timing_available']]
            fixed_index = 'code_bytes' in entry or isinstance(base_filters.get('code_bytes'), int)
            if fixed_index and len(available) != len(full):
                raise ValueError(f'Missing t={threads} timings on single-index curve {entry}')
            points=[timing_at(p,threads) for p in available]
            name=f'palette_t{threads}_wan_{i}'
            curve=sorted(points, key=lambda r: r['alpha']) if fixed_index else frontier(points,'wan_ms')
            write_csv(name+'.csv',curve)
            write_csv(name+'_label.csv',[dict(curve[0],label=rf'{budget:g}\thinspace MiB')])
            lines.append(rf'\addplot[comparison palette=paletteBudget{i}] table[col sep=comma,x=wan_ms,y=accuracy] {{data/current/{name}.csv}};')
        tex(f'comparison_t{threads}_wan',lines)
    generate_matched(config,matched,out,write_csv,macro,tex)
    for pair in pairs:
        for system, suffix in [('palette','One'),('palette2','Two')]:
            p=pair[system]
            for field,label in [('processing_ms','Processing'),('wan_ms','Wan'),('lan_ms','Lan')]:
                macro(pair['id']+suffix+label,timing_prose(p,field))
    for m in matched:
        ident=m['baseline']['system'].capitalize()
        for p,prefix in [(m['baseline'],'Base'),(m['match'],'One' if m['match']['system']=='palette' else 'Two')]:
            for field,label in [('processing_ms','Processing'),('wan_ms','Wan'),('lan_ms','Lan')]:
                macro(ident+prefix+label,timing_prose(p,field))


def generate_matched(config,matched,out,write_csv,macro,tex):
    """Stacked latency and aligned summary strip for one-hop comparisons."""
    methods=config['baseline_systems']
    if len(methods)!=3:
        raise ValueError('The matched comparison layout requires three baseline systems')
    cap=config['matched_comparison']['display_ymax_ms']
    macro('MatchedDisplayMax',f'{cap:g}')
    panels=[]; annotations=[]; strips=[]
    for index,system in enumerate(methods):
        entries=[m for m in matched if m['baseline']['system']==system]
        base=entries[0]['baseline']
        points=[base,next(m['match'] for m in entries if m['match']['system']=='palette')]
        if any(p['threads']!=base['threads'] for p in points):
            raise ValueError(f'Thread mismatch in matched comparison: {system}')
        for x,p in enumerate(points,1):
            p=dict(p,x=x)
            if not math.isclose(sum(p[k] for k in ('stage_client_ms','stage_server_ms','stage_rtt_ms','stage_transfer_ms')),p['wan_ms']):
                raise ValueError(f'Invalid matched breakdown: {system}')
            points[x-1]=p
        name=f'matched_{system}'
        write_csv(name+'.csv',points)
        extra=r',ylabel={WAN latency (ms) $\leftarrow$},legend to name=matchedtiminglegend,legend columns=4' if index==0 else ''
        panels.append(rf'\nextgroupplot[title={{{system.capitalize()}: {base["threads"]} thread'+('s' if base['threads']!=1 else '')+rf'}},xtick={{1,2}},xticklabels={{Baseline,\systemname{{}}}}{extra}]')
        for field,color,label in [('stage_client_ms','matchedClient','Client'),('stage_server_ms','matchedServer','Server'),('stage_transfer_ms','matchedTransfer','Transfer'),('stage_rtt_ms','matchedRtt','RTT')]:
            panels.append(rf'\addplot[fill={color},draw=black!55,line width=0.4pt] table[col sep=comma,x=x,y={field}] {{data/current/{name}.csv}};')
            if index==0:panels.append(rf'\addlegendentry{{{label}}}')
        # Data-coordinate anchors remain accessible outside the clipped axes.
        for p in points:
            x=p['x']; top=min(p['wan_ms'],cap)
            panels.append(rf'\coordinate (matched{index}b{x}) at (axis cs:{x},0);')
            panels.append(rf'\coordinate (matched{index}t{x}) at (axis cs:{x},{top:.8f});')
            panels.append(rf'\coordinate (matched{index}break{x}) at (axis cs:{x},{cap*.9:.8f});')
            if p['wan_ms']>cap:
                annotations.extend([
                    rf'\fill[white] ($(matched{index}break{x})+(-10pt,-3pt)$) -- ($(matched{index}break{x})+(10pt,0pt)$) -- ($(matched{index}break{x})+(10pt,3pt)$) -- ($(matched{index}break{x})+(-10pt,0pt)$) -- cycle;',
                    rf'\draw[black!60,line width=0.35pt] ($(matched{index}break{x})+(-10pt,-3pt)$) -- ($(matched{index}break{x})+(10pt,0pt)$) ($(matched{index}break{x})+(-10pt,0pt)$) -- ($(matched{index}break{x})+(10pt,3pt)$);',
                    rf'\node[font=\scriptsize,anchor=south,fill=white,inner sep=1pt] at ($(matched{index}t{x})+(0,2pt)$) {{{p["wan_ms"]:,.0f}}};'])
        # One row of configuration tuples, set tight so that neighbors do not touch.
        if index==0:
            strips.append(r'\node[font=\scriptsize,anchor=base east,inner sep=1pt] at ($(matchedcost c1r1.south west)+(-0.12cm,-0.92cm)$) {Configuration};')
        for p in points:
            strips.append(rf'\node[font=\scriptsize,anchor=base,inner sep=0pt] at ($(matched{index}b{p["x"]})+(0,-0.92cm)$) {{{row_tuple(p,tight=True)}}};')
        # Values share each bar's horizontal coordinate, as in the original strip.
        for row,(field,label,digits) in enumerate([('wan_ms',r'WAN (ms) $\downarrow$',1),('processing_ms',r'Comp. (ms) $\downarrow$',1),('accuracy',r'MRR@100 (\%) $\uparrow$',2),('comm_mib',r'Comm. (MiB) $\downarrow$',2),('state_mib',r'State (MiB) $\downarrow$',2)]):
            y=-1.33-row*.28
            if index==0:
                strips.append(rf'\node[font=\scriptsize,anchor=base east,inner sep=1pt] at ($(matchedcost c1r1.south west)+(-0.12cm,{y:.2f}cm)$) {{{label}}};')
            for p in points:
                strips.append(rf'\node[font=\scriptsize,anchor=base,inner sep=0pt] at ($(matched{index}b{p["x"]})+(0,{y:.2f}cm)$) {{{p[field]:,.{digits}f}}};')
        for y in (-0.64,-1.04,-2.60):
            strips.append(rf'\draw[black!40,line width=0.3pt] ($(matchedcost c{index+1}r1.south west)+(0,{y}cm)$) -- ($(matchedcost c{index+1}r1.south east)+(0,{y}cm)$);')
    tex('matched_timing_panels',panels)
    tex('matched_timing_annotations',annotations)
    tex('matched_summary_strip',strips)
