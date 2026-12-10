# src/covisit.py : matrice de co-visitation "tout vers tout" (fenêtre 24 h)
import os, glob, gc
import polars as pl

LAST_N = 30
MAX_DT = 24 * 3600 * 1000
TOPK_PART = 50
SESSIONS_PER_GROUP = 50_000

os.makedirs("covisit_parts", exist_ok=True)

def covisit_group(df):
    df = (df.sort(["session", "ts"])
            .group_by("session", maintain_order=True).tail(LAST_N)
            .select("session", "aid", "ts"))
    return (df.join(df, on="session")
              .filter((pl.col("aid") != pl.col("aid_right")) &
                      ((pl.col("ts") - pl.col("ts_right")).abs() < MAX_DT))
              .group_by(["aid", "aid_right"])
              .agg(pl.len().alias("w")))

def process_part(path, out_path):
    df = pl.read_parquet(path, columns=["session", "aid", "ts"])
    df = df.with_columns((pl.col("session") // SESSIONS_PER_GROUP).alias("g"))
    results = [covisit_group(sub.drop("g")) for sub in df.partition_by("g")]
    res = (pl.concat(results)
             .group_by(["aid", "aid_right"]).agg(pl.col("w").sum())
             .sort(["aid", "w"], descending=[False, True])
             .group_by("aid", maintain_order=True).head(TOPK_PART))
    res.write_parquet(out_path)

def top_k(df, k):
    return (df.group_by(["aid", "aid_right"]).agg(pl.col("w").sum())
              .sort(["aid", "w"], descending=[False, True])
              .group_by("aid", maintain_order=True).head(k))

def merge(folder, out_path, k=20, exclude=()):
    """Fusion par lots de 5 fichiers ; exclude=("train_parts_part_025.parquet",) pour la validation."""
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
    for f in files:
        name = os.path.basename(os.path.dirname(f)) + "_" + os.path.basename(f)
        out = os.path.join("covisit_parts", name)
        if os.path.exists(out):
            print("skip", name, flush=True)
            continue
        process_part(f, out + ".tmp")
        os.replace(out + ".tmp", out)
        print("ok", name, flush=True)
        gc.collect()
    merge("covisit_parts", "covisit_top20.parquet")                                   # pour le test
    merge("covisit_parts", "covisit_val_top20.parquet",
          exclude=("train_parts_part_025.parquet",))                                  # pour la validation
    print("TERMINÉ")