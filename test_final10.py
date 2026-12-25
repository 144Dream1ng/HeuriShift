"""Read-only closeout regression tests. Do not time solvers."""
import csv
import json
import unittest

import numpy as np

from final10 import OUT, preflight
import verify10


class Closeout(unittest.TestCase):
    def test_sample(self):
        cohort = preflight()
        self.assertEqual(len(cohort),1000)
        self.assertEqual(sum(r["states"] for r in cohort),6710127)
        self.assertEqual(sum(bool(r["starts"]) for r in cohort),851)
        self.assertEqual(sum(r["max_distance"]>=12 for r in cohort),48)
        skipped = json.loads((OUT/"duplicates.json").read_text())
        self.assertEqual(sorted(r["seed"] for r in cohort+skipped),list(range(1011000,1012009)))

    def test_records_and_interval(self):
        starts = verify10.load_components(OUT/"components.json")
        times, counts = verify10.check_runs(OUT/"runs.csv",starts)
        self.assertEqual(verify10.check_paths(OUT/"paths.csv",starts,counts),0)
        n, *stats = verify10.analyze(starts,times)
        with (OUT/"summary.csv").open(encoding="utf-8-sig") as f:
            primary = next(csv.DictReader(f))
        self.assertEqual((primary["panel"],primary["base"],primary["candidate"],n),
                         ("max","heap","bucket",851))
        np.testing.assert_allclose(np.array(stats)/1e6,
            [float(primary[k]) for k in ("delta_ms","lo","hi")],rtol=1e-10)
