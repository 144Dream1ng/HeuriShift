"""Small-tree genetic programming driven by actual A* expansions."""
import json
import operator
from random import Random

import h5py

from phase6 import DATA, ROOT, CachedBoard, Heuristics, check, get_board, panel, solve, write_table

OUT = ROOT / "results/phase6_gp"
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "min": min, "max": max}
LEAVES = ("X", "Y", "B", 1, 2)
SEEDS = (710001, 710002, 710003)
POP, GENS = 18, 8


class Pressure:
    """Precompute swept cells for each possible blocker position."""
    def __init__(self, h):
        self.board = h.b
        self.corridors = h.corridors
        self.tables = []
        for i, masks in enumerate(h.b.masks):
            table = []
            for p, mask in enumerate(masks):
                ways = []
                if i and mask & h.corridors[0]:
                    for step in (-1, 1):
                        q, swept = p+step, 0
                        while 0 <= q < len(masks):
                            swept |= masks[q]
                            if not masks[q] & h.corridors[0]:
                                ways.append(swept & ~mask)
                                break
                            q += step
                table.append((mask, ways))
            self.tables.append(table)

    def __call__(self, k):
        if self.board.goal(k):
            return 0, 0, 0
        pos = self.board.decode(k)
        full, blocks = 0, []
        for table, p in zip(self.tables, pos):
            mask, ways = table[p]
            full |= mask
            if ways and mask & self.corridors[pos[0]]:
                blocks.append(ways)
        pressure = 0
        for ways in blocks:
            hits = (ways[0] & full).bit_count()
            if hits and len(ways) == 2:
                hits = min(hits, (ways[1] & full).bit_count())
            pressure += hits
        # In solvable boards no horizontal car can be ahead in the exit lane.
        return self.board.n-2-pos[0], 1+len(blocks), pressure


def priority(y, s):
    return y + (32768 + max(-32767, min(32767, s))) / 131072


def compile_tree(t):
    if isinstance(t, tuple):
        op, l, r = t
        a, b, fn = compile_tree(l), compile_tree(r), OPS[op]
        return lambda v: fn(a(v), b(v))
    if t in LEAVES[:3]:
        return operator.itemgetter(LEAVES.index(t))
    if t not in LEAVES:
        raise ValueError(t)
    return lambda v: t


def paths(t):
    yield ()
    if isinstance(t, tuple):
        for i in (1, 2):
            for p in paths(t[i]):
                yield (i,) + p


def replace(t, p, u):
    if not p:
        return u
    items = list(t)
    items[p[0]] = replace(t[p[0]], p[1:], u)
    return tuple(items)


def grow(rng, depth):
    if not depth or rng.random() < .25:
        return rng.choice(LEAVES)
    return (rng.choice(list(OPS)), grow(rng, depth-1), grow(rng, depth-1))


def problems(data, starts):
    for p in starts:
        b = get_board(json.loads(data[str(p["seed"])].attrs["metadata"]))
        board = CachedBoard(b)
        board.pressure = Pressure(board.h)
        yield board, p


def fitness(tree, cases):
    fn = compile_tree(tree)
    lookup = {}
    total = 0
    for board, p in cases:
        def score(k):
            if k not in board.values:
                v = board.pressure(k)
                check(v[1] == board.h.H2(k), "H2 drift")
                board.values[k] = v
            v = board.values[k]
            if v not in lookup:
                lookup[v] = priority(v[1], fn(v))
            return lookup[v]
        r = solve(board, p["key"], score, "A*")
        check(len(r.path) == p["distance"]+1, "training distance")
        total += r.expanded
    return total


def evolve(seed, cases, cache, history, seeded=True):
    rng = Random(seed)
    pop = dict.fromkeys(["Y", ("+", "Y", "B"), ("*", "Y", ("+", "B", 1))])
    if not seeded:
        pop = {}
    for gen in range(GENS):
        while len(pop) < POP:
            pop[grow(rng, 3)] = None
        for t in pop:
            if t not in cache:
                cache[t] = fitness(t, cases)
            history.append(dict(seed=seed, generation=gen, tree=repr(t), expanded=cache[t]))
        elite = sorted(pop, key=lambda t: (cache[t], len(list(paths(t))), repr(t)))[:6]
        pop = dict.fromkeys(elite[:3])
        for _ in range(100):
            if len(pop) == POP:
                break
            a, b = rng.choices(elite, k=2)
            for i in rng.choice(list(paths(b))):
                b = b[i]
            child = replace(a, rng.choice(list(paths(a))), b if rng.random()<.5 else grow(rng, 2))
            if len(list(paths(child))) <= 15:
                pop[child] = None
    return elite[0]


def train(data, seeded=True):
    starts = [p for p in panel(data) if p["panel"] == "max"]
    sample = Random(710000).sample(starts, 64)
    write_table(OUT/"sample.csv", sample)
    cases = list(problems(data, sample))
    history, cache = [], {}
    winners = {}
    for seed in SEEDS:
        winners[seed] = evolve(seed, cases, cache, history, seeded)
        print(seed, winners[seed], cache[winners[seed]], flush=True)
    write_table(OUT/("history.csv" if seeded else "random_history.csv"), history)
    totals = dict.fromkeys(winners.values(), 0)
    for case in problems(data, starts):
        for t in totals:
            totals[t] += fitness(t, [case])
    winner = min(totals, key=lambda t: (totals[t], len(list(paths(t))), repr(t)))
    write_table(OUT/("selection.csv" if seeded else "random_selection.csv"), [dict(seed=s, tree=repr(t), sample=cache[t],
                train=totals[t], selected=int(t==winner)) for s,t in winners.items()])
    return winner


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA, "r") as f:
        print(train(f["train"]))
        print(train(f["train"], False))


