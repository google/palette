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

"""Join native timing records to offline accuracy; retain every source and boundary."""
import json
import math
import statistics
from paper_sources import read_text

MIB = 1 << 20


def read_run(directory, artifacts, wan, lan=None, wire=None):
    lan = lan or {"rtt_ms": 1, "bandwidth_mbps": 10000}
    manifest = json.loads(read_text(directory / 'manifest.json'))
    source = directory / 'samples.jsonl'
    records = [(line, dict(json.loads(text), **(wire or {}))) for line, text in enumerate(read_text(source).splitlines(), 1)]
    measured = [(line, rec) for line, rec in records if not rec['is_warmup']]
    if not measured:
        raise ValueError(f'No measured queries: {source}')
    if manifest['profile'] != 'loopback':
        raise ValueError(f'Expected loopback measurements: {directory}')
    samples = []
    for line, r in measured:
        compute = float(r['online_compute_ms'])
        window = r.get('refreshed_window_queries')
        refresh = 1 / window if window else 0
        maintenance = (r.get('offline_per_query_ms') or 0) + 1000 * refresh * (r.get('refreshed_client_s') or 0)
        online_bytes = r['up_bytes'] + r['down_bytes']
        recurring_bytes = online_bytes + (r.get('offline_per_query_up_bytes') or 0) + (r.get('offline_per_query_down_bytes') or 0) + refresh * (r.get('refreshed_down_bytes') or 0)
        # WAN/LAN latency includes online compute, transmission, and RTTs.
        # Offline transfers contribute only to recurring communication.
        rounds = r['online_rounds']
        rtt = rounds * wan['rtt_ms']
        transfer = 8 * online_bytes / (1000 * wan['bandwidth_mbps'])
        projected = compute + rtt + transfer
        projected_lan = compute + rounds * lan['rtt_ms'] + 8 * online_bytes / (1000 * lan['bandwidth_mbps'])
        sample = dict(online_compute_ms=compute,
                      client_query_ms=r['client_query_ms'], server_ms=r['server_ms'],
                      client_post_ms=r['client_post_ms'], maintenance_ms=maintenance,
                      processing_ms=compute, wan_ms=projected, lan_ms=projected_lan,
                      recurring_bytes=recurring_bytes,
                      stage_client_ms=compute - r['server_ms'],
                      stage_server_ms=r['server_ms'], stage_rtt_ms=rtt,
                      stage_transfer_ms=transfer, timing_line=line)
        if any(not math.isfinite(v) or v < 0 for v in sample.values()):
            raise ValueError(f'Invalid timing sample: {source}')
        samples.append(sample)
    result = {key: statistics.median(r[key] for r in samples) for key in samples[0]
              if not key.startswith('stage_') and key != 'timing_line'}
    # Use the middle query (or average the two middle queries) in WAN order so
    # the displayed additive breakdown sums exactly to the reported median.
    ordered = sorted(samples, key=lambda r: (r['wan_ms'], r['timing_line']))
    middle = ordered[(len(ordered)-1)//2:len(ordered)//2+1]
    for field in ('stage_client_ms', 'stage_server_ms', 'stage_rtt_ms', 'stage_transfer_ms'):
        result[field] = statistics.mean(r[field] for r in middle)
    result['breakdown_source_lines'] = ';'.join(str(r['timing_line']) for r in middle)
    if not math.isclose(sum(result[f] for f in result if f.startswith('stage_')), result['wan_ms']):
        raise ValueError(f'Nonadditive WAN breakdown: {directory}')
    for field in ('up_bytes', 'down_bytes'):
        result[field] = statistics.median(r[field] for _, r in measured)
    for field in ('client_state_bytes', 'server_storage_bytes', 'online_rounds', 'offline_rounds'):
        values = {r[field] for _, r in measured}
        if len(values) != 1:
            raise ValueError(f'{field} changes within {source}')
        result[field] = next(iter(values))
    result.update(timing_available=True, threads=manifest['threads'],
                  timed_queries=len(measured), warmup_queries=len(records)-len(measured),
                  timed_topk=max(r['topk'] for _, r in measured),
                  cpu_model=manifest['host_snapshot']['cpu_model'],
                  timing_source='artifacts/' + str(source.relative_to(artifacts)),
                  timing_source_lines=';'.join(str(line) for line, _ in measured),
                  timing_manifest='artifacts/' + str((directory / 'manifest.json').relative_to(artifacts)))
    return result, manifest, measured


def point_key(point):
    return (point['budget_mib'], point['code_bytes'], point['alpha'], point['alpha2'])


def attach_timings(rows, artifacts, config):
    """Reject mismatched joins and missing measurements inside the timed wire range."""
    counts = {}
    for (dataset, system), points in rows.items():
        lookup = {point_key(p): p for p in points}
        if len(lookup) != len(points):
            raise ValueError(f'Duplicate accuracy geometry: {dataset}/{system}')
        profiles = [config['palette_threads'], *config.get('additional_palette_threads', {}).get(dataset, [])]
        if len(set(profiles)) != len(profiles):
            raise ValueError(f'Duplicate timing profile: {dataset}')
        for p in points:
            p['client_state_bytes'] = p.get('offline_client_state_bytes', p['client_state_bytes'])
            p['offline_client_state_bytes'] = p['client_state_bytes']
            p['timing_available'] = False
            for threads in profiles:
                p[f't{threads}_timing_available'] = False
        pattern = 'tcp_bench/palette_tcp/*/pal-inspire_t*' if system == 'palette' else 'palette2/tcp_bench/palette2_tcp/*/pal2-inspire_t*'
        for directory in sorted((artifacts / dataset).glob(pattern)):
            manifest = json.loads(read_text(directory / 'manifest.json'))
            threads = manifest['threads']
            if threads not in profiles:
                continue
            prefix = f't{threads}_'
            g, c = manifest['geometry'], manifest['config']
            if system == 'palette':
                key = (g['budget_bytes']/MIB, g['bytes_per_doc'], g['alpha'], '')
                geometry = {'K':g['k'], 'P':g['p'], 'H':g['h']}
            else:
                key = (g['budget_mib'], c['b2'], g['alpha_1'], g['alpha_2'])
                geometry = {k:c[v] for k,v in [('K','k1'),('P','p1'),('H','h1'),('K2','k2'),('P2','p2'),('H2','h2')]}
            if key not in lookup:
                raise ValueError(f'No canonical accuracy row for {directory}')
            point = lookup[key]
            if point.get('index_digest') and point['index_digest'] != g.get('index_digest'):
                raise ValueError(f'Index digest mismatch: {directory}')
            if point.get('dtype') and point['dtype'] != c.get('dtype'):
                raise ValueError(f'Dictionary type mismatch: {directory}')
            if point.get('opq_dim') and int(point['opq_dim']) != c.get('opq_dim'):
                raise ValueError(f'OPQ dimension mismatch: {directory}')
            if point[prefix+'timing_available'] or any(point[k] != v for k,v in geometry.items()):
                raise ValueError(f'Duplicate or mismatched timing geometry: {directory}')
            timing, _, measured = read_run(directory, artifacts, config['wan'], config.get('lan'),
                                           {'up_bytes': point['upload_bytes'], 'down_bytes': point['download_bytes']})
            # The native one-color layout still stores a uint16 label per centroid;
            # the offline uncolored cost omits this array. Retain both source values.
            state_delta = timing['client_state_bytes'] - point['offline_client_state_bytes']
            allowed_delta = 2 * point['K'] if system == 'palette' and point['P'] == 1 and c['coloring'] == 'off' else 0
            if state_delta not in (0, allowed_delta) or timing['client_state_bytes'] > point['budget_mib'] * MIB:
                raise ValueError(f'Unexpected client-state difference: {directory}')
            point['native_state_delta_bytes'] = state_delta
            point['state_mib'] = timing['client_state_bytes'] / MIB
            for key, expected in [('online_rounds',1 if system=='palette' else 2)]:
                if any(r[key] != expected for _, r in measured):
                    raise ValueError(f'{key} mismatch for {directory}: {timing[key]} != {expected}')
            verification = json.loads(read_text(directory / 'verification.json'))
            if verification['verified_queries'] < len(measured) or not all(verification[k] for k in ('rankings_match','server_storage_match','client_state_match')):
                raise ValueError(f'Failed native verification: {directory}')
            if timing['timed_topk'] != config['palette_topk']:
                raise ValueError(f'Unexpected native output depth: {directory}')
            for other in profiles:
                other_prefix = f't{other}_'
                if not point[other_prefix+'timing_available']:
                    continue
                for field in ('client_state_bytes','server_storage_bytes','up_bytes','down_bytes','online_rounds','offline_rounds'):
                    if timing[field] != point[other_prefix+field]:
                        raise ValueError(f'{field} changes across thread profiles: {directory}')
            point.update({prefix+field: value for field, value in timing.items()})
            if threads == config['palette_threads']:
                point.update(timing)
        for threads in profiles:
            available = f't{threads}_timing_available'
            missing = [p for p in points if not p[available] and p['comm_mib'] <= config['max_wire_mib']]
            if missing:
                raise ValueError(f'Missing timings within {config["max_wire_mib"]} MiB: {dataset}/{system}/t{threads}, {len(missing)} points')
            counts[f'{dataset}/{system}/t{threads}'] = sum(p[available] for p in points)
    return counts


def prose(value):
    """Format a cost quoted in the text: three significant digits, at most two decimals."""
    value = float(value)
    size = abs(value)
    if size >= 999.5:
        return f'{round(value):,}'.replace(',', '{,}')
    text = f'{value:.{0 if size >= 99.95 else 1 if size >= 9.995 else 2}f}'
    return text.rstrip('0').rstrip('.') if '.' in text else text


def timing_text(point, field, digits=1):
    """Table cell: fixed decimals with a thousands separator."""
    return f'{point[field]:,.{digits}f}' if point.get('timing_available') else '--'


def timing_prose(point, field):
    return prose(point[field]) if point.get('timing_available') else '--'


def timing_at(point, threads):
    """Return a point with its selected measurement, never substitute another profile."""
    prefix = f't{threads}_'
    timing = {key[len(prefix):]: value for key, value in point.items() if key.startswith(prefix)}
    if not timing.get('timing_available'):
        raise ValueError(f'No t={threads} timing for {point_key(point)}')
    result = {key: value for key, value in point.items()
              if not (key.startswith('t') and key.split('_', 1)[0][1:].isdigit())}
    result.update(timing)
    return result


def timing_rows(points):
    for point in points:
        for key, value in point.items():
            if key.startswith('t') and key.endswith('_timing_available') and value:
                yield timing_at(point, int(key.split('_', 1)[0][1:]))
