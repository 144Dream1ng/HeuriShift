"""Independent audit of components.json, runs.csv and paths.csv.

Usage: python verify10.py DIRECTORY
Exit status: 0 audit passed, 1 audit failed, 2 usage error.
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

from puzzle import Board, Vehicle
from search import Reference

N = 6
COMPONENTS = 1000
REPS = 9
METHODS = ("python", "heap", "bucket")
PANELS = ("max", "random")
ORDER_SEED = 1010002
BOOTSTRAP_SEED = 1010003
RESAMPLES = 20000
RUN_FIELDS = ["panel", "seed", "key", "distance", "rep", "method",
              "ns", "expanded", "calls"]
PATH_FIELDS = ["panel", "seed", "key", "distance", "path", "expanded", "calls"]


class AuditError(ValueError):
    """The audited data violates the specification."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def integer(value, where, minimum=0):
    """Accept a genuine JSON integer (not a bool or float)."""
    require(type(value) is int and value >= minimum,
            f"{where}: expected integer >= {minimum}, got {value!r}")
    return value


def csv_integer(text, where, minimum=0):
    """Accept only the plain decimal spelling of an integer."""
    try:
        value = int(text)
    except ValueError:
        raise AuditError(f"{where}: expected integer, got {text!r}") from None
    require(str(value) == text, f"{where}: non-canonical integer {text!r}")
    return integer(value, where, minimum)


def field(record, name, where):
    require(isinstance(record, dict), f"{where}: expected an object")
    require(name in record, f"{where}: missing field {name!r}")
    return record[name]


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        require(next(reader, None) == fields,
                f"{path.name}: header must be {','.join(fields)}")
        rows = []
        for row in reader:
            where = f"{path.name} line {reader.line_num}"
            require(len(row) == len(fields), f"{where}: wrong field count")
            rows.append((where, dict(zip(fields, row))))
    return rows


def load_board(cars, where):
    require(isinstance(cars, list) and cars, f"{where}: cars must be a list")
    vehicles = []
    for i, car in enumerate(cars):
        spot = f"{where} car {i}"
        axis = field(car, "axis", spot)
        lane = integer(field(car, "lane", spot), f"{spot} lane")
        length = integer(field(car, "length", spot), f"{spot} length", 1)
        require(axis in ("H", "V"), f"{spot}: invalid axis {axis!r}")
        require(lane < N and length <= N, f"{spot}: does not fit the board")
        vehicles.append(Vehicle(axis, lane, length))
    lanes = [(car.axis, car.lane) for car in vehicles[1:]]
    require(lanes == sorted(lanes), f"{where}: cars not in canonical order")
    return Board(N, vehicles)


def load_components(path):
    """Return eligible starts in file order, each as a dict."""
    with path.open(encoding="utf-8-sig") as handle:
        records = json.load(handle)
    require(isinstance(records, list) and len(records) == COMPONENTS,
            f"{path.name}: expected a list of exactly {COMPONENTS} components")

    seeds, identifiers, starts = set(), set(), []
    for i, record in enumerate(records):
        where = f"component {i}"
        seed = integer(field(record, "seed", where), f"{where} seed")
        require(seed not in seeds, f"{where}: duplicate seed {seed}")
        seeds.add(seed)

        board = load_board(field(record, "cars", where), where)
        min_key = integer(field(record, "min_key", where), f"{where} min_key")
        board.decode(min_key)
        identifier = (N, board.cars, min_key)
        require(identifier not in identifiers, f"{where}: duplicate component")
        identifiers.add(identifier)

        states = integer(field(record, "states", where), f"{where} states", 1)
        require(states <= board.size, f"{where}: too many states")
        maximum = integer(field(record, "max_distance", where),
                          f"{where} max_distance")
        require(maximum < states, f"{where}: max_distance exceeds state count")

        entries = field(record, "starts", where)
        require(isinstance(entries, list), f"{where}: starts must be a list")
        require((not entries) == (maximum == 0),
                f"{where}: starts must be empty iff max_distance is 0")
        panels = []
        for entry in entries:
            panel = field(entry, "panel", where)
            require(panel in PANELS, f"{where}: invalid panel {panel!r}")
            panels.append(panel)
            key = integer(field(entry, "key", where), f"{where} start key")
            distance = integer(field(entry, "distance", where),
                               f"{where} start distance")
            require(min_key <= key < board.size,
                    f"{where}: start key out of range")
            require(0 < distance <= maximum,
                    f"{where}: start distance exceeds max_distance")
            require(panel != "max" or distance == maximum,
                    f"{where}: max start is not at max_distance")
            starts.append({"panel": panel, "seed": seed, "key": key,
                           "distance": distance, "board": board,
                           "min_key": min_key})
        if entries:
            require(panels == sorted(PANELS),
                    f"{where}: expected one max and one random start")
    require(starts, "no eligible components")
    return starts


def check_identity(row, start, where):
    require(row["panel"] == start["panel"],
            f"{where}: panel {row['panel']!r}, expected {start['panel']!r}")
    for name in ("seed", "key", "distance"):
        value = csv_integer(row[name], f"{where} {name}")
        require(value == start[name],
                f"{where}: {name} {value}, expected {start[name]}")


def read_counts(row, where):
    return tuple(csv_integer(row[name], f"{where} {name}")
                 for name in ("expanded", "calls"))


def check_runs(path, starts):
    """Return per-start timings and per-start search counters by method."""
    rows = read_csv(path, RUN_FIELDS)
    expected = len(starts) * REPS * len(METHODS)
    require(len(rows) == expected,
            f"{path.name}: {len(rows)} rows, expected {expected}")
    stream = random.Random(ORDER_SEED)
    cursor = iter(rows)
    timings, counters = [], []
    for start in starts:
        times = {method: [] for method in METHODS}
        counts = {}
        for rep in range(REPS):
            for method in stream.sample(METHODS, 3):
                where, row = next(cursor)
                check_identity(row, start, where)
                actual = csv_integer(row["rep"], f"{where} rep")
                require(actual == rep, f"{where}: rep {actual}, expected {rep}")
                require(row["method"] == method,
                        f"{where}: method {row['method']!r}, "
                        f"expected {method!r}")
                times[method].append(csv_integer(row["ns"], f"{where} ns", 1))
                current = read_counts(row, where)
                require(counts.setdefault(method, current) == current,
                        f"{where}: expanded/calls vary across repeats")
        timings.append(times)
        counters.append(counts)
    return timings, counters


def check_path(text, start, where):
    try:
        keys = json.loads(text)
    except json.JSONDecodeError as error:
        raise AuditError(f"{where}: invalid path JSON: {error}") from None
    require(isinstance(keys, list) and keys, f"{where}: path must be a list")
    for key in keys:
        integer(key, f"{where} path key", start["min_key"])
    require(keys[0] == start["key"], f"{where}: path has the wrong start")
    require(len(keys) - 1 == start["distance"],
            f"{where}: path has {len(keys) - 1} moves, "
            f"expected {start['distance']}")

    board = start["board"]
    reference = Reference(board)
    states = [board.decode(key) for key in keys]
    require(reference.goal(states[-1]), f"{where}: path does not end at a goal")
    require(not any(reference.goal(state) for state in states[:-1]),
            f"{where}: path reaches a goal before its end")
    for i, state in enumerate(states):
        # Expanding every state, including the last, also rejects overlaps.
        neighbors = set(reference.neighbors(state))
        if i + 1 < len(states):
            require(states[i + 1] in neighbors, f"{where}: illegal move {i}")


def check_paths(path, starts, counters):
    """Validate paths and return how many starts have differing counters."""
    rows = read_csv(path, PATH_FIELDS)
    require(len(rows) == len(starts),
            f"{path.name}: {len(rows)} rows, expected {len(starts)}")
    differing = 0
    for (where, row), start, counts in zip(rows, starts, counters):
        check_identity(row, start, where)
        check_path(row["path"], start, where)
        recorded = read_counts(row, where)
        differing += any(value != recorded for value in counts.values())
    return differing


def analyze(starts, timings):
    """Return n, mean difference and 95% limits in nanoseconds."""
    by_seed = {}
    for start, times in zip(starts, timings):
        if start["panel"] == "max":
            # Integer sums keep the within-seed repeat means exact until here.
            difference = sum(times["bucket"]) - sum(times["heap"])
            by_seed[start["seed"]] = difference / REPS
    values = np.array([by_seed[seed] for seed in sorted(by_seed)], dtype=float)
    n = len(values)
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        n, size=(RESAMPLES, n))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], method="linear")
    return n, float(values.mean()), float(low), float(high)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) != 2:
        print("usage: python verify10.py DIRECTORY", file=sys.stderr)
        return 2
    directory = Path(argv[1])
    try:
        starts = load_components(directory / "components.json")
        timings, counters = check_runs(directory / "runs.csv", starts)
        differing = check_paths(directory / "paths.csv", starts, counters)
        require(not differing, "counter mismatch")
        n, difference, low, high = analyze(starts, timings)
    except (ValueError, OSError, csv.Error) as error:
        print(f"AUDIT FAILED: {error}", file=sys.stderr)
        return 1
    if differing:
        print(f"note: expanded/calls in paths.csv differ from at least one "
              f"method in runs.csv for {differing} starts", file=sys.stderr)
    print(f"n={n}")
    print(f"bucket_minus_heap_ms={difference / 1e6:.9f}")
    print(f"ci95_low_ms={low / 1e6:.9f}")
    print(f"ci95_high_ms={high / 1e6:.9f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

