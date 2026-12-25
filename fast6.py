"""Phase 6-3: compiled sweep dependencies for solvable 6x6 Rush Hour."""
from gp6 import Pressure, compile_tree, priority
from phase6 import Heuristics, H2, H4, scorer

METHODS = ("H2", "H4", "original", "fast_h2", "linear", "fast_gp", "single")


def dependencies(board, i, swept):
    # Only vehicles capable of occupying a swept cell can contribute.
    result = []
    for j, masks in enumerate(board.masks):
        if j == i:
            continue
        hits = tuple((m & swept).bit_count() for m in masks)
        if any(hits):
            result.append((board.weights[j], len(masks), hits))
    return result


def prepare(board, method):
    h = Heuristics(board)
    if method in ("H2", "H4"):
        return scorer(h, H2 if method == "H2" else H4)
    if method == "original":
        pressure = Pressure(h)
        tree = compile_tree(("*", ("+", "B", "Y"), ("+", "B", 1)))

        def original(k):
            v = pressure(k)
            return priority(v[1], tree(v))
        return original
    if method not in METHODS or board.n != 6:
        raise ValueError(method)
    # On solvable boards only vertical cars ahead of the target can block.
    simple = method == "fast_h2"
    pressure = None if simple else Pressure(h)
    lanes = [[] for _ in h.corridors]
    for i, car in enumerate(board.cars):
        if car.axis != "V" or car.lane < 2:
            continue
        masks = board.masks[i]
        if simple:
            table = [bool(m & h.corridors[0]) for m in masks]
        else:
            table = [tuple(dependencies(board, i, way) for way in ways)
                     for _, ways in pressure.tables[i]]
        for x in range(car.lane-1):
            lanes[x].append((board.weights[i], len(masks), table))

    if simple:
        def fast_h2(k):
            x = k % 5
            if x == 4:
                return 0
            y = 1
            for w, base, table in lanes[x]:
                y += table[k//w % base]
            return y + y/1024
        return fast_h2

    conditional = method == "single"
    linear = method == "linear"

    def score(k):
        x = k % 5
        if x == 4:
            return 0
        blocks = []
        for w, base, table in lanes[x]:
            ways = table[k//w % base]
            if ways:
                blocks.append(ways)
        y = len(blocks)+1
        b = 0
        if not conditional or y == 2:
            for ways in blocks:
                hits = 0
                for w, base, counts in ways[0]:
                    hits += counts[k//w % base]
                if hits and len(ways) == 2:
                    other = 0
                    for w, base, counts in ways[1]:
                        other += counts[k//w % base]
                    hits = min(hits, other)
                b += hits
        # At most four blockers, each sweeping at most three cells.
        s = y+2*b if linear else (y+b)*(b+1)
        return y + s/1024
    return score
