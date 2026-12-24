"""Summary helpers for phase 5 selected equations and A* runs."""

from collections import defaultdict
import math
import statistics


_SELECTED_KEY = ("view", "target", "fit_seed", "complexity")
_RUN_KEY = ("view", "target", "fit_seed", "complexity", "panel")
_EXPECTED_PANELS = ("max", "random")


def _row_key(row, fields):
    return tuple(row[f] for f in fields)


def _finite_number(value, field, key):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field} for {key}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {field} for {key}: {value!r}")
    return number


def _count(value, field, key, *, positive=False):
    number = _finite_number(value, field, key)
    if not number.is_integer():
        raise ValueError(f"invalid {field} for {key}: {value!r}")
    result = int(number)
    if result < (1 if positive else 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be {qualifier} for {key}: {value!r}")
    return result


def _sample_sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def _validate(selected, runs):
    seen_selected = set()
    complexity_by_seed = {}
    for row in selected:
        key = _row_key(row, _SELECTED_KEY)
        if key in seen_selected:
            raise ValueError(f"duplicate selected row: {key}")
        seen_selected.add(key)

        seed_key = (row["view"], row["target"], row["fit_seed"])
        complexity = row["complexity"]
        if seed_key in complexity_by_seed and complexity_by_seed[seed_key] != complexity:
            raise ValueError(f"duplicate fit_seed with changed complexity: {seed_key}")
        complexity_by_seed[seed_key] = complexity

        _finite_number(row["macro_mae"], "macro_mae", key)

    seen_runs = set()
    for row in runs:
        key = _row_key(row, _RUN_KEY)
        if key in seen_runs:
            raise ValueError(f"duplicate run row: {key}")
        seen_runs.add(key)

        panel = row["panel"]
        if panel not in _EXPECTED_PANELS:
            raise ValueError(f"unexpected panel: {panel}")
        _count(row["optimal"], "optimal", key)
        _count(row["expanded"], "expanded", key)
        _count(row["puzzles"], "puzzles", key, positive=True)
        _finite_number(row["mean_ms"], "mean_ms", key)

    run_keys_by_panel = defaultdict(set)
    for row in runs:
        run_keys_by_panel[row["panel"]].add(_row_key(row, _SELECTED_KEY))

    for panel in _EXPECTED_PANELS:
        if run_keys_by_panel[panel] != seen_selected:
            missing = seen_selected - run_keys_by_panel[panel]
            extra = run_keys_by_panel[panel] - seen_selected
            raise ValueError(
                f"missing/extra pairs for panel {panel}: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )


def summarize(selected, runs):
    """Summarize selected equations joined with A* runs.

    ``selected`` is a list of dict rows with the selected CSV headers.
    ``runs`` is a list of dict rows with the astar_summary CSV headers.
    Returns one dict per (view, target, panel).
    """
    _validate(selected, runs)

    selected_by_key = {
        _row_key(row, _SELECTED_KEY): row
        for row in selected
    }

    groups = defaultdict(list)
    for row in runs:
        groups[(row["view"], row["target"], row["panel"])].append(row)

    results = []
    for (view, target, panel), group_rows in groups.items():
        macro_maes = []
        optimal_values = []
        expanded_per_seed = []
        ms_values = []

        for run in group_rows:
            key = _row_key(run, _SELECTED_KEY)
            sel = selected_by_key[key]
            macro_maes.append(_finite_number(sel["macro_mae"], "macro_mae", key))
            optimal_values.append(_count(run["optimal"], "optimal", key))
            expanded = _count(run["expanded"], "expanded", key)
            puzzles = _count(run["puzzles"], "puzzles", key, positive=True)
            expanded_per_seed.append(expanded / puzzles)
            ms_values.append(_finite_number(run["mean_ms"], "mean_ms", key))

        n = len(group_rows)
        record = {
            "view": view,
            "target": target,
            "panel": panel,
            "n_seeds": n,
            "mean_macro_mae": statistics.mean(macro_maes),
            "sd_macro_mae": _sample_sd(macro_maes),
            "optimal_count": sum(optimal_values),
            "mean_optimal": statistics.mean(optimal_values),
            "sd_optimal": _sample_sd(optimal_values),
            "expanded_per_puzzle": statistics.mean(expanded_per_seed),
            "sd_expanded_per_puzzle": _sample_sd(expanded_per_seed),
            "mean_ms": statistics.mean(ms_values),
            "sd_ms": _sample_sd(ms_values),
        }
        results.append(record)

    results.sort(key=lambda r: (r["view"], r["target"], r["panel"]))
    return results
