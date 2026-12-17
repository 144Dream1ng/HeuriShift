import unittest
from pathlib import Path

from pilot import components, read, records
from puzzle import canonical, generate
from search import Reference, component_id, descending_path, traverse


class Rules(unittest.TestCase):
    def test_one_move_at_every_distance(self):
        b, k = canonical(5, [("H", 2, 2, 0)])
        self.assertEqual(list(b.neighbors(k)), [1, 2, 3])
        self.assertEqual(traverse(b, [3])[0], {3: 0, 2: 1, 1: 1, 0: 1})
        path, stats = Reference(b).solve((0,))
        self.assertEqual(path, [(0,), (3,)])
        self.assertEqual(stats.expanded, 3)
        self.assertEqual(Reference(b).solve((3,))[1].expanded, 0)

    def test_cannot_jump_over_blocker(self):
        b, k = canonical(5, [("H", 2, 2, 0), ("V", 2, 2, 1)])
        self.assertTrue(all(b.decode(i)[0] == 0 for i in b.neighbors(k)))
        self.assertEqual(len(Reference(b).solve((0, 1))[0])-1, 2)

    def test_all_goals_are_sources(self):
        b, k = canonical(5, [("H", 2, 2, 3), ("H", 0, 2, 0)])
        all_keys, _ = traverse(b, [k])
        d, _ = traverse(b, [s for s in all_keys if b.goal(s)], all_keys)
        self.assertEqual(sum(v == 0 for v in d.values()), 4)
        self.assertEqual(d[b.encode((0, 3))], 1)
        self.assertEqual(all_keys[b.encode((0, 3))], 2)

    def test_same_lane_and_relabeling(self):
        pieces = [("H", 2, 2, 3), ("V", 0, 2, 3), ("V", 0, 3, 0)]
        b, start = canonical(5, pieces)
        c, end = canonical(5, [("H", 2, 2, 1), *pieces[:0:-1]])
        self.assertEqual(component_id(b, traverse(b, [start])[0]),
                         component_id(c, traverse(c, [end])[0]))

    def test_disconnected_same_lanes(self):
        # A truck covering the middle row separates the two sides of the lane.
        a = [("H", 2, 2, 0), ("V", 2, 3, 0)]
        b, k = canonical(5, a)
        c, j = canonical(5, [("H", 2, 2, 3), a[1]])
        self.assertNotEqual(component_id(b, traverse(b, [k])[0]),
                            component_id(c, traverse(c, [j])[0]))
        self.assertEqual(Reference(b).solve(b.decode(k))[0], [])

    def test_six_by_six_counterexample(self):
        b, k = canonical(6, [("H", 2, 2, 0), ("H", 0, 2, 1), ("H", 0, 2, 3),
                             ("V", 2, 2, 1), ("V", 3, 2, 1), ("H", 3, 2, 2)])
        self.assertEqual(len(Reference(b).solve(b.decode(k))[0])-1, 4)
        keys, _ = traverse(b, [k])
        d, _ = traverse(b, [s for s in keys if b.goal(s)], keys)
        self.assertEqual(d[k], 4)
        self.assertEqual(len(descending_path(b, d, k)), 5)

    def test_all_mixed_radix_indices(self):
        b, _, _ = generate(20261217)
        for i in range(2304):
            self.assertEqual(b.encode(b.decode(i)), i)


class SavedRun(unittest.TestCase):
    def test_replay_and_certify(self):
        import h5py
        for tag in ("p56", "p64", "p72"):
            folder = Path(__file__).resolve().parent/"results"/tag
            plan = read(folder/"plan.json")
            states = set()
            with h5py.File(folder/"states.h5", "r") as f:
                for rec in records(folder, "discover"):
                    b, k, _ = generate(rec["seed"], lengths=plan["lengths"])
                    self.assertEqual(b.render(k), rec["initial"])
                    keys, _ = traverse(b, [k])
                    self.assertEqual(set(keys), set(f[str(rec["representative"])]["key"]))
                for b, rec in components(plan, folder, "check"):
                    data = f[str(rec["seed"])][:]
                    d = {int(r["key"]): int(r["distance"]) for r in data}
                    self.assertTrue((data["distance"] == data["forward_distance"]).all())
                    for k, v in d.items():
                        # Check the stored labels against the shortest-path recurrence.
                        self.assertEqual(v, 0 if b.goal(k) else 1+min(d[j] for j in b.neighbors(k)))
                        physical = (b.cars, k)
                        self.assertNotIn(physical, states)
                        states.add(physical)
            self.assertEqual(len(states), read(folder/"summary.json")["states"])


if __name__ == "__main__":
    unittest.main()
