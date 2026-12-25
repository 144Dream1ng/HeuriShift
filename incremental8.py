"""Incremental A* on solvable 6x6 slide-cost boards with length 2/3 vehicles."""
from heapq import heappop, heappush
from time import perf_counter_ns

from solvers import Result

CORRIDOR = tuple(sum(1 << (12+c) for c in range(x+2, 6)) for x in range(5))


def sweeps(lane, length):
    """For each position, masks of cells entered to leave row 2."""
    def mask(start, stop):
        return sum(1 << (r*6+lane) for r in range(start, stop))
    table = []
    for p in range(7-length):
        if p <= 2 < p+length:
            down = mask(p+length, 3+length)
            up = mask(0,p) if length == 2 else down
            table.append((up,down))
        else:
            table.append(None)
    return tuple(table)


SWEEPS = {(c,l):sweeps(c,l) for c in range(2,6) for l in (2,3)}


def prepare_gp(board):
    lanes = [[] for _ in CORRIDOR]
    for car, w, base in zip(board.cars, board.weights, board.bases):
        if car.axis == "V" and car.lane >= 2:
            entry = w, base, SWEEPS[car.lane,car.length]
            for x in range(car.lane-1):
                lanes[x].append(entry)

    def score(k, full, x):
        if x == 4:
            return 0, 0
        watch = CORRIDOR[x]
        y = 1 + (full & watch).bit_count()
        b = 0
        if y > 1:
            for w, base, table in lanes[x]:
                ways = table[k//w % base]
                if ways:
                    a, d = ways
                    watch |= a | d
                    b += min((full & a).bit_count(), (full & d).bit_count())
        return y*1024 + (y+b)*(b+1), watch
    return score


def search(board, start, method, *, reuse=True):
    begin = perf_counter_ns()
    if board.n != 6 or method not in ("fast_gp", "fast_h2"):
        raise ValueError("expected 6x6 and fast_gp or fast_h2")
    gp = prepare_gp(board) if method == "fast_gp" else None
    cars = list(zip(board.masks, board.weights, board.bases))
    full = 0
    for masks,w,base in cars:
        full |= masks[start//w % base]
    x = start % 5
    if gp:
        h, watch = gp(start,full,x)
    else:
        watch = CORRIDOR[x]
        h = (1+(watch & full).bit_count())*1025 if watch else 0
    best = {start:0}
    heap = [(h,0,0,start,full,watch,None)]
    result = Result(iterations=1, calls=1)
    serial = 0
    while heap:
        f,_,g,k,full,watch,prev = heappop(heap)
        if best[k] != g:
            continue
        if k % 5 == 4:
            path = [k]
            while prev is not None:
                parent,prev = prev
                path.append(parent)
            result.path = tuple(reversed(path))
            break
        result.expanded += 1
        trace = k,prev
        cost = g+1
        parent_h = f-g*1024
        for masks,w,base in cars:
            p = k//w % base
            old = masks[p]
            rest = full ^ old
            for step in (-1,1):
                q = p+step
                while 0 <= q < base and not rest & masks[q]:
                    new = masks[q]
                    j = k+(q-p)*w
                    q += step
                    if cost >= best.get(j, cost+1):
                        continue
                    best[j] = cost
                    child = rest | new
                    if gp:
                        # Check BOTH masks: a blocker can slide but still cover row 2.
                        if reuse and w != 1 and not (old | new) & watch:
                            h, dep = parent_h, watch
                        else:
                            h, dep = gp(j,child,j%5)
                            result.calls += 1
                    else:
                        dep = CORRIDOR[j%5]
                        h = (1+(child & dep).bit_count())*1025 if dep else 0
                        result.calls += 1
                    serial += 1
                    heappush(heap,(cost*1024+h,serial,cost,j,child,dep,trace))
    result.total_ns = perf_counter_ns()-begin
    return result

