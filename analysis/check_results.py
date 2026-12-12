import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(42, 47)
MODELS = tuple(f"E{i}" for i in range(6))


def read(name):
    with (ROOT / "results" / f"oct-slo-{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def index(name, keys):
    rows = read(name)
    data = {tuple(r[k] for k in keys): r for r in rows}
    assert len(data) == len(rows), f"Duplicate keys in {name}"
    return data


def check(a, b, tol=1e-8):
    assert math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0), (a, b)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    runs = index("runs", ["model", "seed"])
    groups = index("subgroups", ["model", "seed"])
    expected = {(m, str(s)) for m in MODELS[:-1] for s in SEEDS} | {("E5", "42")}
    assert set(runs) == set(groups) == expected
    means = index("means", ["model"])
    gm = index("subgroup-means", ["model"])
    assert set(means) == set(gm) == {(m,) for m in MODELS}
    for key, r in runs.items():
        assert 1 <= int(r["epoch"]) <= 10 and float(r["temperature"]) > 0
        for field, n in [("sens", 261), ("spec", 2739), ("risk50", 1500)]:
            v = float(r[field]) * n
            check(v, round(v), 0.00001)
        g = groups[key]
        for field in ["white_black", "female_male"]:
            a, b = field.split("_")
            check(g[field], float(g[a]) - float(g[b]))
    for source, target in [(runs, means), (groups, gm)]:
        for (model,), row in target.items():
            records = [r for (m, _), r in source.items() if m == model]
            for field, value in row.items():
                if field == "model":
                    continue
                if field == "auc_sd":
                    if model == "E5":
                        assert not value
                    else:
                        check(value, stdev(float(r["auc"]) for r in records))
                else:
                    check(value, mean(float(r[field]) for r in records))
    intervals = index("paired-intervals", ["contrast", "metric"])
    assert len(intervals) == 9
    for (contrast, metric), row in intervals.items():
        a, b = contrast.split("-")
        data = runs if metric == "auc" else groups
        differences = [float(data[a, str(i)][metric]) - float(data[b, str(i)][metric]) for i in SEEDS]
        check(mean(differences), row["delta"])
        assert float(row["low"]) < float(row["high"])
    val = index("e0-e5-seeds-42-44-validation", ["model", "seed"])
    hist = index("e0-e4-seeds-42-44-history", ["model", "seed", "epoch"])
    assert len(hist) == 150 and set(val) == {k for k in runs if int(k[1]) <= 44}
    for key, row in val.items():
        assert runs[key]["epoch"] == row["epoch"]
        if key[0] != "E5":
            scores = [float(hist[key + (str(i),)]["auc"]) for i in range(1, 11)]
            check(max(scores), row["auc"], 0.000051)
            check(scores[int(row["epoch"]) - 1], row["auc"], 0.000051)
    print("Table 1    AUROC       AP     Sens.    Spec.")
    for m in MODELS:
        r = means[m,]
        print(f"{m:8} {float(r['auc']):7.4f}  {float(r['ap']):7.4f}  {float(r['sens']):7.1%}  {float(r['spec']):7.1%}")
    print("\nTable 2       E1       E3    E3-E1    E3-E4")
    for seed in [*SEEDS, "Mean"]:
        a, b, c = [float((means[m,] if seed == "Mean" else runs[m, str(seed)])["auc"])
                   for m in ("E1", "E3", "E4")]
        print(f"{str(seed):8} {a:7.4f}  {b:7.4f}  {b-a:+7.4f}  {b-c:+7.4f}")
    print("\n26 checkpoints verified. Interval endpoints require private scores.")


if __name__ == "__main__":
    main()
