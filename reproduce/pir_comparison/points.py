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

"""Pick 16 representative shapes from data/paper_shapes.csv -> data/points16.csv.

Split log2(W) and log2(M) at their quartiles (4 x 4 cells) and take, in each cell, the shape
closest (in log space) to the cell's median. Run: python -m pir_comparison.points
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

from pir_comparison.common import read_csv

DATA = Path(__file__).parent / "data"


def main() -> None:
    shapes = [{k: (int(v) if k in "MWP" else v) for k, v in r.items()}
              for r in read_csv(DATA / "paper_shapes.csv")]
    lw = lambda s: math.log2(s["W"])
    lm = lambda s: math.log2(s["M"])

    def cuts(f):
        v = sorted(map(f, shapes))
        return [v[len(v) * k // 4] for k in (1, 2, 3)]

    wc, mc = cuts(lw), cuts(lm)
    cells = {}
    for s in shapes:
        cells.setdefault((sum(lw(s) > c for c in wc), sum(lm(s) > c for c in mc)), []).append(s)
    assert len(cells) == 16, "every quartile cell is populated"
    points = []
    for cell in sorted(cells):
        g = cells[cell]
        mw, mm = statistics.median(map(lw, g)), statistics.median(map(lm, g))
        points.append(min(g, key=lambda s: (lw(s) - mw) ** 2 + (lm(s) - mm) ** 2))
    points.sort(key=lambda s: (s["W"], s["M"]))
    with open(DATA / "points16.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "M", "W", "P", "dataset"], lineterminator="\n")
        w.writeheader()
        for i, s in enumerate(points, 1):
            w.writerow({"id": f"S{i:02d}", "M": s["M"], "W": s["W"], "P": s["P"], "dataset": s["dataset"]})
    print(f"wrote {len(points)} points to {DATA / 'points16.csv'}")


if __name__ == "__main__":
    main()
