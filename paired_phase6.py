import csv
from statistics import median
from random import Random
from phase6 import OUT, write_table


def main():
    with (OUT/"runs.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    rng = Random(700001)
    for tag in ("max", "random"):
        values = {(r["seed"], r["method"]): int(r["expanded"]) for r in rows
                  if r["panel"] == tag and r["rep"] == "0"}
        diffs = [v-values[s,"H2"] for (s,m),v in values.items() if m == "learned"]
        n = len(diffs)
        samples = sorted(sum(rng.choices(diffs, k=n))/n for _ in range(10000))
        output.append(dict(panel=tag, n=n, fewer=sum(d<0 for d in diffs),
                           same=diffs.count(0), more=sum(d>0 for d in diffs),
                           median=median(diffs), mean=sum(diffs)/n,
                           lo=samples[250], hi=samples[9749]))
    write_table(OUT/"paired.csv", output)


if __name__ == "__main__":
    main()
