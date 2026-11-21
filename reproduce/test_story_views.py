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

"""Audit generated story-figure selections against the full canonical point set."""
import argparse
import csv
import json
from pathlib import Path
import re
import unittest

from paper_story_views import crossover_accuracy, minimum_cost
from paper_views import select

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reproduce/data'
MIB = 1 << 20


class StorySelections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads((DATA / 'current/story_selections.json').read_text())
        with (DATA / 'current/points.csv').open() as stream:
            cls.points = list(csv.DictReader(stream))
        sample = cls.audit['compare']['anchors'][0]['points'][0]
        for point in cls.points:
            for field, value in sample.items():
                if field not in point or point[field] == '':
                    continue
                if isinstance(value, bool):
                    point[field] = point[field] == 'True'
                elif isinstance(value, (int, float)):
                    point[field] = float(point[field])
        numbers = (DATA / 'current/numbers.tex').read_text()
        cls.macros = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}', numbers))

    def source(self, view, system):
        points = [p for p in self.points if p['dataset'] == view['dataset'] and p['system'] == system]
        return select(points, view.get('filters', {}))

    def test_threshold_selection(self):
        points = [dict(accuracy=24, comm_mib=3, state_mib=1),
                  dict(accuracy=23, comm_mib=1, state_mib=1),
                  dict(accuracy=25, comm_mib=2, state_mib=2)]
        self.assertEqual(minimum_cost(points, 24), points[2])
        self.assertIsNone(minimum_cost(points, 26))

    def test_compare_frontiers_and_crossovers(self):
        view = self.audit['config']['compare']
        budget = view['budget_mib']
        threads = view['threads']
        for system in ('palette', 'palette2'):
            curve = self.audit['compare']['frontiers'][system]
            with (DATA / f'current/story_front_{system}.csv').open() as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(len(curve), len(exported))
            self.assertTrue(all(p['budget_mib'] == budget and p['system'] == system for p in curve))
            self.assertTrue(all(a['accuracy'] < b['accuracy'] and a['comm_mib'] <= b['comm_mib']
                                for a, b in zip(curve, curve[1:])))

        with (DATA / 'current/story_crossover.csv').open() as stream:
            csv_rows = list(csv.DictReader(stream))
        self.assertEqual([float(r['state_cap_mib']) for r in csv_rows], view['caps_mib'])
        by_cap = {}
        for entry, row in zip(self.audit['compare']['crossovers'], csv_rows, strict=True):
            cap = entry['state_cap_mib']
            limit = round(cap * MIB)
            comm_pts = {s: [p for p in self.source(view, s) if p['client_state_bytes'] <= limit]
                        for s in ('palette', 'palette2')}
            wan_pts = {s: [dict(p, wan_ms=p[f't{threads}_wan_ms'])
                           for p in comm_pts[s] if p[f't{threads}_timing_available']]
                       for s in ('palette', 'palette2')}
            comm_cross, comm_flips = crossover_accuracy(comm_pts['palette'], comm_pts['palette2'], 'comm_mib')
            wan_cross, wan_flips = crossover_accuracy(wan_pts['palette'], wan_pts['palette2'], 'wan_ms')
            self.assertEqual(entry['comm_flips'], comm_flips)
            self.assertEqual(entry['wan_flips'], wan_flips)
            self.assertAlmostEqual(float(row['comm']), comm_cross, places=2)
            self.assertAlmostEqual(float(row['wan']), wan_cross, places=2)
            self.assertAlmostEqual(float(row['palette_max']), max(p['accuracy'] for p in comm_pts['palette']), places=4)
            self.assertAlmostEqual(float(row['palette2_max']), max(p['accuracy'] for p in comm_pts['palette2']), places=4)
            by_cap[cap] = (comm_cross, wan_cross)

        self.assertEqual(int(self.macros['paperStoryCrossCommOne']), round(by_cap[min(view['caps_mib'])][0]))
        self.assertEqual(int(self.macros['paperStoryCrossCommFour']), round(by_cap[budget][0]))
        self.assertEqual(int(self.macros['paperStoryCrossCommLarge']), round(by_cap[max(view['caps_mib'])][0]))
        self.assertEqual(int(self.macros['paperStoryCrossWanFour']), round(by_cap[budget][1]))

    def test_compare_anchors(self):
        view = self.audit['config']['compare']
        for pair in self.audit['compare']['anchors']:
            for point in pair['points']:
                self.assertEqual(point['budget_mib'], pair['budget_mib'])
                self.assertGreaterEqual(point['accuracy'], pair['target'])
                eligible = [p for p in self.source(view, point['system'])
                            if p['budget_mib'] == pair['budget_mib'] and p['accuracy'] >= pair['target']]
                self.assertAlmostEqual(point['comm_mib'], min(p['comm_mib'] for p in eligible))

    def test_ablation_slices(self):
        view = self.audit['config']['ablations']
        for kind, sweep, fixed_fields in [
            ('probes', 'alpha2', ('K', 'P', 'H', 'K2', 'H2', 'index_digest')),
            ('width', 'code_bytes', ('K', 'P', 'H', 'K2', 'P2', 'H2')),
        ]:
            options = view[kind]['fine_factors' if kind == 'probes' else 'code_bytes']
            for series in self.audit['ablations'][kind]:
                points = series['points']
                self.assertEqual([p[sweep] for p in points], sorted(options))
                self.assertEqual(len({tuple(p[f] for f in fixed_fields) for p in points}), 1)
                for p in points:
                    self.assertEqual(p['dataset'], view['dataset'])
                    self.assertEqual(p['system'], 'palette2')
                    self.assertTrue(all(p[f] == v for f, v in (view['filters'] | series['fixed']).items()))
                    self.assertGreater(p['hit_fraction'], 0)
                    self.assertLessEqual(p['hit_fraction'], 1)

    def test_equal_state_frontiers(self):
        view = self.audit['config']['regimes']
        for series in self.audit['regimes']:
            points, metric = series['points'], series['metric']
            self.assertTrue(points)
            for point in points:
                self.assertEqual(point['budget_mib'], series['budget_mib'])
                self.assertEqual(point['system'], series['system'])
                if metric == 'wan_ms':
                    self.assertTrue(point['timing_available'])
                    self.assertEqual(point['threads'], view['threads'])
            self.assertTrue(all(a['accuracy'] < b['accuracy'] and a[metric] <= b[metric]
                                for a, b in zip(points, points[1:])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args, unittest_args = parser.parse_known_args()
    DATA = args.data_dir.resolve()
    unittest.main(argv=[__file__, *unittest_args])
