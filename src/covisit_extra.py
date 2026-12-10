# src/covisit_extra.py : matrices "b2b" (panier/commande, 14 jours) et "short" (produit suivant, 1 h)
import os, glob, gc
import polars as pl

LAST_N = 30
TOPK_PART = 60
SESSIONS_PER_GROUP = 50_000

# nom : (type min à gauche, type min à droite, fenêtre en ms, orienté dans le temps ?)
CONFIGS = {
    "b2b":   (1, 1, 14 * 24 * 3600 * 1000, False),
    "short": (0, 0, 1 * 3600 * 1000,       True),
}

def pairs(df, lmin, rmin, max_dt, directed):
    df = (df.sort(["session", "ts"])
            .group_by("session", maintain_order=True).tail(LAST_N)
            .select("session", "aid", "ts", "type"))
    L = df.filter(pl.col("type") >= lmin).select("session", "aid", "ts")
    R = (df.filter(pl.col("type") >= rmin)
           .select("session", pl.col("aid").alias("aid_right"), pl.col("ts").alias("ts_right")))
    p = L.join(R, on="session").filter(pl.col("aid") != pl.col("aid_right"))
    dt = pl.col("ts_right") - pl.col("ts")
    if directed:
        p = (p.filter((dt > 0) & (dt < max_dt))
              .with_columns((1.0 - dt / max_dt).cast(pl.Float32).alias("w")))
    else:
        p = (p.filter(dt.abs() < max_dt)
              .with_columns(pl.lit(1.0, dtype=pl.Float32).alias("w")))
    return p.group_by(["aid", "aid_right"]).agg(pl.col("w").sum())

def process_part(path, out_path, cfg):
    df = pl.read_parquet(path, columns=["session", "aid", "ts", "type"])
    df = df.with_columns((pl.col("session") // SESSIONS_PER_GROUP).alias("g"))
    res = [pairs(sub.drop("g"), *cfg) for sub in df.partition_by("g")]
    out = (pl.concat(res).group_by(["aid", "aid_right"]).agg(pl.col("w").sum())
             .sort(["aid", "w"], descending=[False, True])
             .group_by("aid", maintain_order=True).head(TOPK_PART))
    out.write_parquet(out_path)

def top_k(df, k):
    return (df.group_by(["aid", "aid_right"]).agg(pl.col("w").sum())
              .sort(["aid", "w"], descending=[False, True])
              .group_by("aid", maintain_order=True).head(k))

def merge(folder, out_path, k=40, exclude=()):
    files = [f for f in sorted(glob.glob(f"{folder}/*.parquet"))
             if os.path.basename(f) not in exclude]
    merged = None
    for i in range(0, len(files), 5):
        batch = pl.concat([pl.read_parquet(f) for f in files[i:i + 5]])
        if merged is not None:
            batch = pl.concat([merged, batch])
        merged = top_k(batch, 50)
    top_k(merged, k).write_parquet(out_path)

if __name__ == "__main__":
    files = sorted(glob.glob("train_parts/*.parquet")) + sorted(glob.glob("test_parts/*.parquet"))
    for name, cfg in CONFIGS.items():
        d = f"covisit_{name}_parts"
        os.makedirs(d, exist_ok=True)
        for f in files:
            tag = os.path.basename(os.path.dirname(f)) + "_" + os.path.basename(f)
            out = os.path.join(d, tag)
            if os.path.exists(out):
                print("skip", name, tag, flush=True)
                continue
            process_part(f, out + ".tmp", cfg)
            os.replace(out + ".tmp", out)
            print("ok", name, tag, flush=True)
            gc.collect()
        merge(d, f"top40_{name}_full.parquet")
        merge(d, f"top40_{name}_val.parquet", exclude=("train_parts_part_025.parquet",))
    print("TERMINÉ")