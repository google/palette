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

"""Regenerate paper data from its pinned artifact snapshot.

Run: python3 reproduce/generate_paper_data.py
Accuracy, serialized byte counts, retained state, and native timing records are
joined by index geometry. Every selected point retains its artifact sources.
WAN latency uses the configured network model; the shared-key alternative is never used.
"""
import argparse
import hashlib
import shutil
import tempfile
import csv
import json
import math
from pathlib import Path
from paper_sources import configure, track, read_text, hashes
from reinspire_profile import hop_bytes, PROFILE_ID

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = None
WIRE_ROWS = {}
DATA = ROOT / 'reproduce/data'
OUT = DATA / 'current'
MIB = 1 << 20
DATASETS = ('msmarco_tasb', 'sift1m_k100', 'sift10m_k100', 'sift100m_k100')
NAMES = dict(zip(DATASETS, ('MS MARCO', 'SIFT1M', 'SIFT10M', 'SIFT100M')))

def csv_rows(path):
    with track(path).open(newline='') as f:
        return list(csv.DictReader(f))

def write_csv(name, rows):
    assert rows, name
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader(); w.writerows(rows)

def points(ds, system):
    rel = f'artifacts/{ds}/' + ('offline/payload/payload.csv' if system == 'palette' else 'palette2/offline/palette2_payload.csv')
    out=[]
    for line,r in enumerate(csv_rows(ARTIFACTS / Path(rel).relative_to('artifacts')),2):
        if r['status'] != 'complete': continue
        one = system == 'palette'
        k=int(r['K' if one else 'K_1']); p=int(r['P' if one else 'P_1']); h=int(r['H' if one else 'H_1'])
        b=int(r['B' if one else 'B_2'])
        if one:
            up,down=hop_bytes(k,p,h*b)
            assert sum(hop_bytes(k,p,h*b))==int(r['reinspire_total_bytes']), (rel,line)
        else:
            assert int(r['bundle_rows'])==int(r['hop1_bundle_rows'])==int(r['hop2_bundle_rows'])==1
            up1,dn1=hop_bytes(k,p,int(r['W_1']))
            up2,dn2=hop_bytes(int(r['K_2']),int(r['P_2']),int(r['W_2']))
            assert (*hop_bytes(k,p,int(r['W_1'])),*hop_bytes(int(r['K_2']),int(r['P_2']),int(r['W_2'])))==tuple(int(r[z]) for z in ('hop1_upload_bytes','hop1_download_bytes','hop2_upload_bytes','hop2_download_bytes'))
            up,down=up1+up2,dn1+dn2
            assert sum(int(r[z]) for z in ('hop1_upload_bytes','hop1_download_bytes','hop2_upload_bytes','hop2_download_bytes'))==int(r['online_bytes'])==int(r['total_communication_bytes'])
        wire = WIRE_ROWS[rel.removeprefix('artifacts/'),line]
        assert wire['protocol_profile']==PROFILE_ID
        assert (up,down)==(int(wire['upload_bytes']),int(wire['download_bytes'])), (rel,line)
        metric='RR@100' if ds=='msmarco_tasb' else 'R@10'
        state=int(r['client_state_bytes']); budget=float(r['budget_mib'])
        assert state<=round(budget*MIB)
        out.append(dict(dataset=ds,system=system,budget_mib=budget,code_bytes=b,
            alpha=float(r['alpha' if one else 'alpha_1']),alpha2='' if one else float(r['alpha_2']),
            alpha_hat=float(r['alpha_hat' if one else 'alpha_hat_1']),
            K=k,P=p,H=h,K2='' if one else int(r['K_2']),P2='' if one else int(r['P_2']),H2='' if one else int(r['H_2']),
            metric=metric,accuracy=100*float(r[metric]),comm_mib=(up+down)/MIB,
            upload_bytes=up,download_bytes=down,client_state_bytes=state,state_mib=state/MIB,
            payload_mib=(int(r['payload_bytes']) if one else p*int(r['W_1'])+int(r['P_2'])*int(r['W_2']))/MIB,
            dtype=r.get('dtype','int8'),opq_dim=r.get('opq_dim',''),index_digest=r.get('index_digest',''),
            source=rel,source_line=line))
    return out

def frontier(rows, cost='comm_mib'):
    result=[]; best=-1
    for r in sorted(rows,key=lambda r:(r[cost],-r['accuracy'])):
        if r['accuracy']>best:
            result.append(r);best=r['accuracy']
    return result

def best(rows,target):
    eligible=[r for r in rows if r['accuracy']>=target]
    return min(eligible,key=lambda r:(r['comm_mib'],r['state_mib'],-r['accuracy'])) if eligible else None

def baselines(ds, timing_config):
    from paper_timing import read_run
    from paper_configs import baseline_values, encode
    base=ARTIFACTS/ds
    reports={}
    for method in ('tiptoe','pacmann','amora'):
        path=base/'offline/baselines'/method/'report.csv'
        if path.exists():reports.update({r['method']:r for r in csv_rows(path)})
    rows=[]; metric='RR@100' if ds=='msmarco_tasb' else 'R@10'
    for d in sorted((base/'tcp_bench/baselines/tcp_bench').glob('*_t*')):
        label=d.name.rsplit('_t',1)[0];system=label.split('_',1)[0]
        manifest=json.loads(read_text(d/'manifest.json'))
        if manifest['threads'] != timing_config['baseline_threads'][system]:continue
        cfg=manifest.get('config',{})
        keys=[label,system]
        if 'k' in cfg and 'ef' in cfg:keys.insert(0,f"{label}_k{cfg['k']}_ef{cfg['ef']}")
        # Preserve the paper's explicit uncentered-IP accuracy comparison;
        # native timings retain the released scorer and the same graph geometry.
        if ds=='msmarco_tasb' and system=='pacmann':keys.insert(0,'pacmann_uncentered_ip')
        key=next((key for key in keys if key in reports),None)
        if key is None:continue
        timing, _, _ = read_run(d, ARTIFACTS, timing_config['wan'], timing_config.get('lan'))
        values=baseline_values(system,cfg,timing['online_rounds'],timing_config['pacmann_search_width'])
        rows.append(dict(timing, dataset=ds,system=system,label=label,config=encode(values),accuracy=100*float(reports[key][metric]),
            comm_mib=timing['recurring_bytes']/MIB,
            state_mib=timing['client_state_bytes']/MIB,accuracy_key=key,
            accuracy_source=f'artifacts/{ds}/offline/baselines/{system}/report.csv',
            byte_source=timing['timing_source']))
    return rows


def coloring_views():
    """Derive the two tables of the coloring/padding ablation figure from the legacy CSVs."""
    with (DATA/'coloring_padding.csv').open(newline='') as f:
        reach={(int(r['n_probe']),r['coloring'],r['padding']):100*float(r['reach']) for r in csv.DictReader(f)}
    # Candidate reach with nearby padding minus that of uncolored routing with zero padding, in pp.
    with (DATA/'coloring_gain.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['n_probe','uncolored','local_search','random'])
        for p in sorted({k[0] for k in reach}):
            w.writerow([p]+[f"{reach[p,c,'useful']-reach[p,'off','dummy']:.4f}" for c in ('off','localsearch','random')])
    # Rank retention at the largest probe count on a reach-weighted axis: a rank starts at the share
    # of uncolored reach added by the ranks before it. The last row closes the step plot at 100%.
    with (DATA/'rank_retention.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    probes=max(int(r['n_probe']) for r in rows)
    ranks=sorted((r for r in rows if int(r['n_probe'])==probes),key=lambda r:int(r['rank']))
    total=sum(float(r['delta_useful']) for r in ranks)
    before=0.0
    with (DATA/'coloring_ranks.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['rank','reach_before','kept_random','kept_local_search'])
        for r in ranks:
            w.writerow([r['rank'],f'{100*before/total:.4f}',f"{100*float(r['retention_random']):.4f}",f"{100*float(r['retention_localsearch']):.4f}"])
            before+=float(r['delta_useful'])
        w.writerow([ranks[-1]['rank'],'100.0000',f"{100*float(ranks[-1]['retention_random']):.4f}",f"{100*float(ranks[-1]['retention_localsearch']):.4f}"])

def generate(config):
    OUT.mkdir(parents=True,exist_ok=True)
    rows={(ds,s):points(ds,s) for ds in DATASETS for s in ('palette','palette2')}
    from paper_timing import attach_timings, timing_text, timing_at, timing_rows
    timing_counts=attach_timings(rows, ARTIFACTS, config['timing'])
    allrows=[r for rs in rows.values() for r in rs]
    write_csv('points.csv',allrows)
    write_csv('timings.csv',list(timing_rows(allrows)))
    for (ds,s),rs in rows.items():
        for budget in sorted({r['budget_mib'] for r in rs}):
            write_csv(f'{ds}_{s}_g{budget:g}.csv',frontier([r for r in rs if r['budget_mib']==budget]))
    pairs=[]
    for choice in config['headlines']:
        ds,budget,target=choice['dataset'],choice['budget_mib'],choice['target']
        a=best([r for r in rows[ds,'palette'] if r['budget_mib']==budget],target)
        assert a, f'No Palette point reaches {target} at {ds}/{budget} MiB'
        b=best([r for r in rows[ds,'palette2'] if r['budget_mib']==budget],a['accuracy'])
        assert a and b
        pairs.append(dict(id=choice['id'],dataset=ds,budget_mib=budget,target=target,palette=a,palette2=b,ratio=a['comm_mib']/b['comm_mib']))
    (OUT/'headline_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
    from paper_configs import row_tuple
    lines=[]
    for p in pairs:
        if lines:
            lines.append(r'\midrule')
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{NAMES[p['dataset']]}}}}}" + r" \\")
        for system, name in [('palette', r'\systemname{}'), ('palette2', r'\systemnametwo{}')]:
            row=p[system]
            cells=[name, row_tuple(row),
                   f"{row['accuracy']:.2f}", f"{row['comm_mib']:.2f}",
                   timing_text(row, 'processing_ms'), timing_text(row, 'wan_ms')]
            lines.append(' & '.join(cells)+r" \\")
    (OUT/'headline_rows.tex').write_text('\n'.join(lines)+'\n')
    baseline=baselines('msmarco_tasb', config['timing']);write_csv('baselines.csv',baseline)
    for system in config['baseline_systems']:
        write_csv(f'baseline_{system}.csv',frontier([r for r in baseline if r['system']==system]))
    selected=[];tex=[]
    for system in config['baseline_systems']:
        base=max((r for r in baseline if r['system']==system),key=lambda r:(r['accuracy'],-r['comm_mib'],-r['wan_ms']))
        tex.append(f"{system.capitalize()} & {base['accuracy']:.2f} & {base['comm_mib']:.2f} & {base['state_mib']:.2f} & {base['threads']} & {timing_text(base,'processing_ms')} & {timing_text(base,'wan_ms')} \\\\")
        for s,macro in [('palette',r'\systemname{}'),('palette2',r'\systemnametwo{}')]:
            match=best(rows['msmarco_tasb',s],base['accuracy']);assert match
            match=timing_at(match,base['threads'])
            selected.append({'baseline':base,'match':match})
            tex.append(f"{macro} & {match['accuracy']:.2f} & {match['comm_mib']:.2f} & {match['state_mib']:.2f} & {match.get('threads','--')} & {timing_text(match,'processing_ms')} & {timing_text(match,'wan_ms')} \\\\")
        tex.append(r'\midrule')
    (OUT/'matched_rows.tex').write_text('\n'.join(tex[:-1])+'\n')
    (OUT/'matched_points.json').write_text(json.dumps(selected,indent=2)+'\n')
    (DATA/'representation.csv').write_text(read_text(ARTIFACTS/'msmarco_tasb/offline/representation/representation.csv'))
    # Refresh routing data; exclude requests that cannot realize alpha=1.
    (DATA/'geometry.csv').write_text(read_text(ARTIFACTS/'msmarco_tasb/offline/routing/geometry.csv'))
    coloring_views()
    budget=[r for r in csv_rows(ARTIFACTS/'msmarco_tasb/offline/routing/budget.csv') if r['status']=='complete' and r['alpha_feasible']=='True']
    write_csv('budget.csv',budget)
    for stem, spec, header in [
        ('headline', 'llrrrr', r'System & Configuration & \shortstack{Acc.\\(\%)} & \shortstack{Comm.\\(MiB)} & \shortstack{Comp.\\(ms)} & \shortstack{WAN\\(ms)} \\'),
        ('matched', 'lrrrrrr', r'System & MRR@100 (\%) & Comm. (MiB) & State (MiB) & Threads & Computation (ms) & WAN (ms) \\'),
    ]:
        body=(OUT/f'{stem}_rows.tex').read_text()
        table=r'\begin{tabular}{'+spec+'}\n'+r'\toprule'+'\n'+header+'\n'+r'\midrule'+'\n'+body+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'
        (OUT/f'{stem}_table.tex').write_text(table)
    summary={'complete_points':len(allrows),'byte_checks':len(allrows),'counts':{f'{d}/{s}':len(rs) for (d,s),rs in rows.items()},'timing_points':sum(p['timing_available'] for p in allrows),'timing_runs':sum(timing_counts.values()),'timing_counts':timing_counts,'baseline_timing_points':len(baseline)}
    (OUT/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    from paper_views import generate_views
    sift_baselines = {dataset: baselines(dataset, config['timing']) for dataset in DATASETS[1:]}
    generate_views(config, rows, pairs, selected, ARTIFACTS, OUT, write_csv, frontier,
                   evaluation_examples(config, rows, sift_baselines), sift_baselines)
    return summary

def evaluation_examples(config, rows, sift_baselines):
    """Choose least-traffic complete points meeting each evaluation target."""
    from paper_views import select
    view = config['evaluation']
    msmarco_target = view['msmarco_target']
    comparisons = {'msmarco': {}, 'sift': {}}
    if 'msmarco_series' in view:
        small_spec, large_spec = view['msmarco_series']
        specs = [('Small', small_spec), ('Large', large_spec)]
    else:
        small, large = view['msmarco_budgets_mib']
        specs = [('Small', {'budget_mib': small}), ('Large', {'budget_mib': large})]
    for key, spec in specs:
        point = best(select(rows['msmarco_tasb', 'palette'], spec), msmarco_target)
        if point is None:
            raise ValueError(f'No MS MARCO Palette point at {spec} reaches {msmarco_target}%')
        comparisons['msmarco'][key] = point
    if 'msmarco_saturation' in view:
        sat_pool = select(rows['msmarco_tasb', 'palette'], view['msmarco_saturation'])
        comparisons['msmarco_saturation'] = max(sat_pool, key=lambda p: (p['accuracy'], -p['comm_mib']))

    for dataset in DATASETS[1:]:
        candidates = sift_baselines[dataset] + rows[dataset, 'palette'] + rows[dataset, 'palette2']
        comparisons['sift'][NAMES[dataset]] = {}
        for system in ('palette', 'palette2', 'amora', 'pacmann'):
            point = best([p for p in candidates if p['system'] == system], view['sift_target'])
            if point is None:
                raise ValueError(f"No {system} point on {dataset} reaches {view['sift_target']}% recall")
            comparisons['sift'][NAMES[dataset]][system] = point
    return comparisons


def main():
    global ARTIFACTS, DATA, OUT, WIRE_ROWS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'reproduce/paper_views.json')
    from paper_artifacts import DEFAULT_LOCK, load_lock, snapshot_path, verify_snapshot
    parser.add_argument('--artifacts-dir', type=Path, default=ROOT/'artifacts', help='directory containing the pinned artifacts')
    parser.add_argument('--artifacts-lock', type=Path, default=DEFAULT_LOCK)
    parser.add_argument('--output-dir', type=Path, default=DATA)
    parser.add_argument('--code-width-budget', type=float)
    parser.add_argument('--palette-budgets', type=float, nargs='+')
    args=parser.parse_args()
    try:
        artifact_snapshot = load_lock(args.artifacts_lock)
        ARTIFACTS = verify_snapshot(args.artifacts_dir or snapshot_path(artifact_snapshot), artifact_snapshot)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    destination=args.output_dir.resolve()
    if destination == ROOT or destination.is_relative_to(ARTIFACTS) or ARTIFACTS.is_relative_to(destination):
        parser.error('output-dir must be a dedicated generated-data directory')
    if destination.exists() and any(destination.iterdir()) and destination != ROOT/'reproduce/data' and not (destination/'artifact_source.json').exists():
        parser.error('refusing to overwrite a nonempty directory without an extraction manifest')
    configure(ARTIFACTS)
    profile=json.loads(read_text(ARTIFACTS/'protocols/reinspire.json'))
    if profile['profile_id'] != PROFILE_ID:
        parser.error('artifact protocol profile does not match the extractor')
    WIRE_ROWS={(r['source'],int(r['source_line'])):r for r in csv.DictReader(read_text(ARTIFACTS/'protocols/communication.csv').splitlines())}

    config=json.loads(args.config.read_text())
    if args.code_width_budget is not None:config['code_width']['budget_mib']=args.code_width_budget
    if args.palette_budgets is not None:
        config['palette_frontier']['budgets_mib']=args.palette_budgets
        config['palette_frontier'].pop('series',None)
    # Validate and generate into a clean directory before touching existing outputs.
    with tempfile.TemporaryDirectory(prefix='palette-extract-') as tmp:
        DATA=Path(tmp)/'data';OUT=DATA/'current';OUT.mkdir(parents=True)
        for source in sorted((ARTIFACTS/'supplementary/data').rglob('*.csv')):
            target=DATA/source.relative_to(ARTIFACTS/'supplementary/data')
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(track(source),target)
        summary=generate(config)
        (DATA/'README.md').write_text('Generated by reproduce/generate_paper_data.py. Do not edit.\nSee reproduce/README.md for sources, filters, and regeneration.\n')
        inputs=hashes()
        outputs={str(p.relative_to(DATA)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(DATA.rglob('*')) if p.is_file()}
        manifest={'artifact_snapshot':artifact_snapshot,'artifacts_sha256':inputs,'config':config,'outputs_sha256':outputs,'timing_in_paper':True}
        manifest.update(protocol_profile=PROFILE_ID)
        published = ROOT/'reproduce/carousel_sift100m.json'
        manifest['published_inputs_sha256'] = {
            str(source.relative_to(ROOT)): hashlib.sha256(source.read_bytes()).hexdigest()
            for source in (published, ROOT/'reproduce/reported_numbers.json')
        }
        (DATA/'artifact_source.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
        destination.mkdir(parents=True,exist_ok=True)
        # Only remove obsolete generated files and retired in-data extractors.
        for old in destination.rglob('*'):
            if old.is_file() and not (DATA/old.relative_to(destination)).exists():
                if old.suffix in ('.csv','.tex','.json','.md','.py','.pyc'):old.unlink()
        shutil.copytree(DATA,destination,dirs_exist_ok=True)
    print(json.dumps(summary))

if __name__=='__main__':main()
