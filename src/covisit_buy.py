# src/covisit_buy.py : matrice "produit vu vers produit ajouté au panier / commandé"
import os, glob, gc
import polars as pl

LAST_N = 30
MAX_DT = 24 * 3600 * 1000
TOPK_PART = 50
SESSIONS_PER_GROUP = 50_000

os.makedirs("covisit_buy_parts", exist_ok=True)

def buy_group(df):
    df = (df.sort(["session", "ts"])
            .group_by("session", maintain_order=True).tail(LAST_N)
            .select("session", "aid", "ts", "type"))
    right = (df.filter(pl.col("type") >= 1)
               .rename({"aid": "aid_right", "ts": "ts_right", "type": "type_right"}))
    return (df.select("session", "aid", "ts")
              .join(right, on="session")
              .filter((pl.col("aid") != pl.col("aid_right")) &
                      ((pl.col("ts") - pl.col("ts_right")).abs() < MAX_DT))
              .with_columns(pl.when(pl.col("type_right") == 2).then(3).otherwise(1).alias("w"))
              .group_by(["aid", "aid_right"])
              .agg(pl.col("w").sum()))

def process_part(path, out_path):
    df = pl.read_parquet(path, columns=["session", "aid", "ts", "type"])
    df = df.with_columns((pl.col("session") // SESSIONS_PER_GROUP).alias("g"))
    results = [buy_group(sub.drop("g")) for sub in df.partition_by("g")]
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
        out = os.path.join("covisit_buy_parts", name)
        if os.path.exists(out):
            print("skip", name, flush=True)
            continue
        process_part(f, out + ".tmp")
        os.replace(out + ".tmp", out)
        print("ok", name, flush=True)
        gc.collect()
    merge("covisit_buy_parts", "covisit_buy_top20.parquet")
    merge("covisit_buy_parts", "covisit_buy_val_top20.parquet",
          exclude=("train_parts_part_025.parquet",))
    print("TERMINÉ")