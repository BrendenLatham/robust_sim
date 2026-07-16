"""consolidate.py -- merge per-instance shards into the star-schema parquet tables
described in DATA_SCHEMA.md. Idempotent; safe to re-run as more shards land.

Usage:  python consolidate.py            # -> data/*.parquet
"""
import os, glob, pickle, json
import pandas as pd
from config import CONFIG


def _flatten(rows):
    """Turn list-valued cells (policies, trigger_sa) into JSON strings so parquet
    stays columnar and typed."""
    for r in rows:
        for k, v in list(r.items()):
            if isinstance(v, (list, tuple, dict)):
                r[k] = json.dumps(v)
    return rows


def main():
    out = CONFIG.sweep.out_dir
    shard_dir = os.path.join(out, "shards")
    shards = sorted(glob.glob(os.path.join(shard_dir, "*.pkl")))
    if not shards:
        raise SystemExit(f"no shards in {shard_dir}; run driver.py first")

    tables = dict(static=[], shift=[], episodes=[], timeseries=[], runs=[])
    for sh in shards:
        with open(sh, "rb") as f:
            b = pickle.load(f)
        tables["static"].append(b["static"])
        tables["shift"].extend(b["shift"])
        tables["episodes"].extend(b["episodes"])
        tables["timeseries"].extend(b["timeseries"])
        tables["runs"].extend(b["runs"])

    names = dict(static="instances", shift="shift", episodes="episodes",
                 timeseries="timeseries", runs="runs")
    for key, rows in tables.items():
        if not rows:
            continue
        df = pd.DataFrame(_flatten(rows if key != "static" else list(rows)))
        path = os.path.join(out, names[key] + ".parquet")
        df.to_parquet(path, index=False)
        print(f"{names[key]:12s} {len(df):8d} rows  {df.shape[1]:2d} cols -> {path}")


if __name__ == "__main__":
    main()
