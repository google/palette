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

"""Artifact-derived values quoted in design ablations and appendix tables."""
import csv
import json
import math
from paper_sources import track, read_text


def add_evidence(artifacts, out, macro):
    def read(path):
        with track(artifacts/path).open() as f:
            return list(csv.DictReader(f))
    def one(rows, **filters):
        selected=[r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
        if len(selected)!=1:
            raise ValueError(f'Expected one evidence row for {filters}, got {len(selected)}')
        return selected[0]
    rep=read('msmarco_tasb/offline/representation/representation.csv')
    def score(kind, width, dtype='int8'):
        return 100*float(one(rep,representation=kind,requested_budget_bytes=width,dtype=dtype)['RR@100'])
    dense=100*float(one(rep,representation='dense')['RR@100'])
    macro('DenseAccuracy',f'{dense:.2f}')
    macro('OpqSmallAccuracy',f"{score('opq',48):.1f}")
    macro('PcaSmallAccuracy',f"{score('pca_tiptoe',48):.1f}")
    macro('OpqDenseGap',f"{dense-score('opq',96):.1f}")
    macro('OpqPqSmallGain', f"{score('opq',48)-score('pq',48):.1f}")
    opq_small = one(rep, representation='opq', requested_budget_bytes=48, dtype='int8')
    pq_small = one(rep, representation='pq', requested_budget_bytes=48, dtype='int8')
    macro('OpqPqDictionaryRatio', f"{int(opq_small['client_state_bytes'])/int(pq_small['client_state_bytes']):.0f}")
    widths={r['requested_budget_bytes'] for r in rep if r['representation']=='opq' and r['dtype']=='int8'}
    gap=max(abs(score('opq',w)-score('opq',w,'fp32')) for w in widths)
    # A bound rounded upward, rather than a rounded observed maximum.
    macro('DictionaryGap',f'{math.ceil(gap*10)/10:.1f}')
    geometry=read('msmarco_tasb/offline/routing/geometry.csv')
    routing_meta=json.loads(read_text(artifacts/'msmarco_tasb/offline/routing/geometry.json'))
    for key,name in [('documents','MarcoDocuments'),('queries','MarcoQueries')]:
        macro(name,format(int(routing_meta[key]),',').replace(',',r'{,}'))
    routing=[r for r in geometry if r['coloring']=='off' and r['centroid_compression']=='fp32']
    color_losses = [100*(float(row['reach'])-float(one(geometry, n_probe=row['n_probe'],
                    coloring='localsearch', centroid_compression='fp32')['reach']))
                    for row in routing if int(row['n_probe']) >= 2]
    macro('RoutingColorLossBound', str(math.ceil(max(color_losses))))
    macro('RoutingColorLossMin', f'{min(color_losses):.1f}')
    macro('RoutingColorLossMax', f'{max(color_losses):.1f}')
    fine_float = one(geometry, n_probe=32, coloring='localsearch', centroid_compression='fp32')
    fine_code = one(geometry, n_probe=32, coloring='localsearch', centroid_compression='pq96')
    macro('RoutingCompressionLoss', f"{100*(float(fine_float['reach'])-float(fine_code['reach'])):.1f}")
    macro('RoutingFineClusters', format(int(fine_code['n_clusters']), ',').replace(',', r'{,}'))
    slots=[int(r['candidate_slots']) for r in routing]
    for value,name in [(min(slots),'RoutingSlotsMin'),(max(slots),'RoutingSlotsMax')]:
        macro(name,format(value,',').replace(',',r'{,}'))
    for probe,name in [(1,'CoarseReach'),(32,'FineReach')]:
        row=one(geometry,n_probe=probe,coloring='off',centroid_compression='fp32')
        macro(name,f"{100*float(row['reach']):.0f}")
    budget=read('msmarco_tasb/offline/routing/budget.csv')
    for code,name in [('pq96','CompressedReach'),('fp32','FloatReach')]:
        row=one(budget,budget_mib='8.0',coloring='localsearch',centroid_compression=code)
        macro(name,f"{100*float(row['reach']):.1f}")
    padding = read('supplementary/data/coloring_padding.csv')
    useful = [row for row in padding if row['padding'] == 'useful']
    # Gain of nearby over zero padding for uncolored routing, the top curve of the ablation figure.
    padding_gains = [100*(float(row['reach'])-float(one(padding, n_probe=row['n_probe'],
                     coloring=row['coloring'], padding='dummy')['reach']))
                     for row in useful if row['coloring'] == 'off']
    macro('PaddingGainMin', f'{min(padding_gains):.1f}')
    macro('PaddingGainMax', f'{max(padding_gains):.1f}')
    legacy_losses = [100*(float(one(padding, n_probe=row['n_probe'], coloring='off',
                     padding='useful')['reach'])-float(row['reach']))
                     for row in useful if row['coloring'] == 'localsearch']
    macro('PaddingColorLossBound', str(math.ceil(max(legacy_losses))))
    # Random balanced coloring against uncolored routing, both with nearby padding.
    random_losses = [100*(float(one(padding, n_probe=row['n_probe'], coloring='off',
                     padding='useful')['reach'])-float(row['reach']))
                     for row in useful if row['coloring'] == 'random' and int(row['n_probe']) >= 2]
    macro('RandomColorLossMin', f'{min(random_losses):.1f}')
    macro('RandomColorLossMax', f'{max(random_losses):.1f}')
    macro('RandomColorStdMax', f"{max(100*float(row['reach_std']) for row in padding if row['coloring'] == 'random'):.1f}")
    retention=[r for r in read('supplementary/data/rank_retention.csv') if r['n_probe']=='32']
    share=sum(float(r['delta_useful']) for r in retention if int(r['rank'])<=3)/sum(float(r['delta_useful']) for r in retention)
    macro('TopRankShare',f'{100*share:.0f}')
    amora=one(read('sift1m_k100/offline/baselines/amora/report.csv'),method='amora_bv2_bn2_t2')
    macro('AmoraSiftRecall',f"{100*float(amora['R@10']):.1f}")

    reference=json.loads(read_text(artifacts/'supplementary/pacmann_reference.json'))
    report=read('msmarco_tasb/offline/baselines/pacmann/report.csv')
    for source,name in [('reported_graph','PacmannReported'),('token_graph','PacmannToken'),('prefix_dense','PrefixDense'),('cache_hit_percent','PacmannCacheHit'),('uncached_queries','PacmannUncached')]:
        macro(name,reference[source])
    def percent(value):return f'${value:.2f}\\%$'
    lines=[]
    for label,graph,exact in [('1.\\ Paper reported (512-char)','reported_graph','reported_exact'),('2.\\ 512-token corpus','token_graph','token_exact')]:
        lines.append(f'{label} & $1{{,}}000$ & centered $L_2$ & {percent(reference[graph])} & -- & {percent(reference[exact])} \\\\')
    for label,method,ip in [('3.\\ All 5,193 queries','pacmann',False),('4.\\ Uncentered IP','pacmann_uncentered_ip',True),('3b.\\ 3 + uncapped','pacmann_no_partition_drops',False),('4b.\\ 4 + uncapped','pacmann_uncentered_ip_no_partition_drops',True)]:
        row=one(report,method=method)
        if label.startswith('3b'):lines.append(r'\midrule')
        queries=f"{int(row['queries']):,}".replace(',',r'{,}')
        scoring='IP' if ip else r'centered $L_2$'
        graph=100*float(row['RR@100']);recall=100*float(row['R@100'])
        lines.append(f"{label} & ${queries}$ & {scoring} & {percent(graph)} & {percent(recall)} & {percent(reference['ip_exact' if ip else 'centered_exact'])} \\\\")
        if method=='pacmann':macro('PacmannCentered',f'{graph:.2f}')
    (out/'pacmann_rows.tex').write_text('\n'.join(lines)+'\n')
    table = (r'\begin{tabular}{@{}l r l r r r@{}}'+'\n'+r'\toprule'+'\n'
             +r'\textbf{Configuration} & \textbf{Queries} & \textbf{Scoring} & \textbf{Graph} & \textbf{R@100} & \textbf{192-D} \\'+'\n'
             +r'\midrule'+'\n'+'\n'.join(lines)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    (out/'pacmann_table.tex').write_text(table)
    # Keep the standalone export current as well as the generated table rows.
    (out.parent/'pacmann_reproduction.csv').write_text(read_text(artifacts/'msmarco_tasb/offline/baselines/pacmann/report.csv'))

def add_prose_numbers(artifacts, out, macro, rows, matched, evaluation, config):
    """Generate computed results and selected parameters quoted in prose."""
    import hashlib
    from pathlib import Path

    from pir_comparison_figure import rounds_of
    from reinspire_profile import DEGREE, MASK_THRESHOLD, PROFILE_ID, response_bytes

    def integer(value):
        return f'{int(value):,}'.replace(',', r'{,}')
    def words(value):
        return {1:'one',2:'two',3:'three',4:'four',5:'five',6:'six',7:'seven',8:'eight',9:'nine',10:'ten'}.get(int(value),integer(value))
    catalog=json.loads(Path(__file__).with_name('reported_numbers.json').read_text())
    for name, entry in catalog['references'].items():
        macro(name, entry['value'])
    shapes=[(-(-k//p),w,p) for points in rows.values() for row in points for k,p,w in rounds_of(row)]
    comparison=catalog['pir_comparison']
    geometry_hash=hashlib.sha256(json.dumps(sorted(shapes),separators=(',',':')).encode()).hexdigest()
    if comparison['profile_id']!=PROFILE_ID or comparison['geometry_sha256']!=geometry_hash:
        raise ValueError('PIR prose numbers do not match the profile/table geometry; regenerate with pir_comparison_figure.py --numbers-file')
    for name,digest in comparison['csv_sha256'].items():
        if hashlib.sha256((out.parent/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'PIR prose numbers do not match {name}; regenerate the comparison summary')
    for name,value in comparison['numbers'].items():
        macro(name,value)

    best=evaluation['sift']['SIFT100M'];one,two=best['palette'],best['palette2']
    macro('SiftWanSeconds',f"{max(one['wan_ms'],two['wan_ms'])/1000:.1f}")
    from paper_comparison import carousel_sift100m
    carousel=carousel_sift100m(config['timing'])
    speed=min(carousel['processing_ms']/r['processing_ms'] for r in (one,two))
    macro('CarouselComputeRatio',math.ceil(speed)-1)
    macro('CarouselSiftWanRatio',math.floor(carousel['wan_ms']/max(one['wan_ms'],two['wan_ms'])))
    macro('CarouselSiftRecall',f"{carousel['accuracy']:.2f}")
    macro('CarouselSiftComm',f"{carousel['comm_mib']:.1f}")
    macro('CarouselSiftProcessing',integer(round(carousel['processing_ms'])))
    macro('CarouselSiftWan',integer(round(carousel['wan_ms'])))
    macro('CarouselMaxKeysMiB',f"{json.loads(Path(__file__).with_name('carousel_sift100m.json').read_text())['evaluation_keys_mb']*1e6/(1<<20):.0f}")
    macro('SiftWanRatio',math.floor(min(best[s]['wan_ms'] for s in ('pacmann','amora'))/max(one['wan_ms'],two['wan_ms'])))
    macro('SiftCommRatio',f"{math.floor(10*min(best[s]['comm_mib'] for s in ('pacmann','amora'))/max(one['comm_mib'],two['comm_mib']))/10:.1f}")
    macro('OneStateRatio',math.floor(min(best[s]['state_mib'] for s in ('pacmann','amora'))/one['state_mib']))
    macro('TwoStateRatio',math.floor(min(best[s]['state_mib']/two['state_mib'] for s in ('pacmann','amora'))))
    macro('SiftAmoraComputeRatio',math.floor(best['amora']['processing_ms']/one['processing_ms']))
    macro('MarcoBestBaselineAccuracy',f"{max(m['baseline']['accuracy'] for m in matched):.1f}")
    assert all(two['comm_mib']<r['comm_mib']/2 for s,r in best.items() if s not in ('palette','palette2'))
    tiptoe=next(m for m in matched if m['baseline']['system']=='tiptoe' and m['match']['system']=='palette')
    base,point=tiptoe['baseline'],tiptoe['match']
    macro('TiptoeCommRatio',10*(math.ceil(base['comm_mib']/point['comm_mib']/10)-1))
    macro('TiptoeStateRatio',f"{base['state_mib']/point['state_mib']:.1f}")
    macro('TiptoeComputeRatio',f"{base['processing_ms']/point['processing_ms']:.1f}")
    macro('MarcoTargetGapBound',math.ceil(100*float(next(r for r in csv.DictReader(read_text(artifacts/'msmarco_tasb/offline/representation/representation.csv').splitlines()) if r['representation']=='dense')['RR@100'])-config['evaluation']['msmarco_target']))
    for name,field in [('Small','SIFT1M'),('Large','SIFT100M')]:
        for system,label in [('pacmann','Pacmann'),('amora','Amora')]:
            row=evaluation['sift'][field][system]
            macro('Sift'+name+label+'Steps',int(row['config'].split(';')[0]))
    pacmann=next(m['baseline'] for m in matched if m['baseline']['system']=='pacmann')
    macro('PacmannMatchedRounds',pacmann['online_rounds'])
    amora=next(m['baseline'] for m in matched if m['baseline']['system']=='amora')
    for name,value in zip(['Iterations','ScoreBatch','NeighborBatch'],map(int,amora['config'].split(';'))):
        macro('AmoraBest'+name+'Word',words(value))
    macro('PacmannLargeHintsGiB',f"{best['pacmann']['state_mib']/1024:.1f}")

    all_real=[]
    for dataset,system in rows:
        if system!='palette2':continue
        for row in csv.DictReader(read_text(artifacts/dataset/'palette2/offline/palette2_payload.csv').splitlines()):
            if row['status']=='complete':all_real.append(100*float(row['P_hit'])/int(row['P_2']))
    macro('RealLookupPercentFloor',math.ceil(min(all_real))-1)
    metadata=json.loads(read_text(artifacts/'msmarco_tasb/offline/routing/geometry.json'))
    macro('RoutingTargetSlots',integer(round(math.sqrt(float(metadata['rho'])*int(metadata['documents'])))))
    macro('RoutingExampleProbes',32)
    macro('RoutingBudget',8)
    # Fixed study widths also label the representation and routing evidence.
    widths=(48,96,192)
    for name,width in zip(['Small','Medium','Large'],widths):macro('Code'+name+'Bytes',width)
    profile=json.loads(read_text(artifacts/'protocols/reinspire.json'))
    macro('CompleteConfigurations',integer(profile['configurations']))
    macro('MaxQueryFailureBits',f"{-profile['estimated_max_query_failure_log2']:.1f}")
    macro('TargetQueryFailureBits',f"{-profile['target_query_failure_log2']:g}")
    macro('ProfileKeyBytes',integer(profile['key_bytes']))
    macro('ProfilePayloadBytes',integer(DEGREE*2))
    macro('ProfileSmallResponseBytes',integer(response_bytes(MASK_THRESHOLD)))
    macro('ProfileLargeResponseBytes',integer(response_bytes(MASK_THRESHOLD+1)))
    degree=int(catalog['references']['PacmannGraphDegree']['value'])
    partitions=degree//2
    lookups=degree*int(pacmann['config'].split(';')[1])
    macro('PacmannPartitions',partitions)
    macro('PacmannLookupsPerRound',lookups)
    macro('PacmannLookupsPerPartitionWord',words(lookups//partitions))
    macro('PacmannLookupsPerSearch',integer(lookups*pacmann['online_rounds']))
    for label,dataset in [('Marco','msmarco_tasb'),('SiftSmall','sift1m_k100'),('SiftMedium','sift10m_k100'),('SiftLarge','sift100m_k100')]:
        counts={json.loads(read_text(path))['clusters'] for path in (artifacts/dataset/'tcp_bench/baselines/tcp_bench').glob('*/amora_meta.json')}
        if len(counts)!=1:raise ValueError(f'Expected one Amora partition count for {dataset}: {counts}')
        macro(label+'AmoraPartitions',counts.pop())
