# src/convert.py : JSONL vers Parquet, par morceaux, reprenable
import os, io, itertools
import polars as pl

SRC = r"C:\Users\Ben Fares Mohamed\otto"   # dossier contenant train.jsonl et test.jsonl
TYPE_MAP = {"clicks": 0, "carts": 1, "orders": 2}

def convert_chunks(src, dst_dir, n=500_000):
    os.makedirs(dst_dir, exist_ok=True)
    with open(src, "rb") as f:
        i = 0
        while True:
            lines = list(itertools.islice(f, n))
            if not lines:
                break
            final = os.path.join(dst_dir, f"part_{i:03d}.parquet")
            if os.path.exists(final):
                print(f"{dst_dir}: part {i} déjà présent, skip", flush=True)
                i += 1
                continue
            df = pl.read_ndjson(io.BytesIO(b"".join(lines)))
            out = (
                df.explode("events")
                  .select(
                      pl.col("session").cast(pl.Int32),
                      pl.col("events").struct.field("aid").cast(pl.Int32),
                      pl.col("events").struct.field("ts").cast(pl.Int64),
                      pl.col("events").struct.field("type")
                        .replace_strict(TYPE_MAP, return_dtype=pl.Int8)
                        .alias("type"),
                  )
            )
            tmp = final + ".tmp"
            out.write_parquet(tmp)
            os.replace(tmp, final)
            print(f"{dst_dir}: part {i} ok ({out.height:,} lignes)", flush=True)
            i += 1

if __name__ == "__main__":
    convert_chunks(os.path.join(SRC, "test.jsonl"), "test_parts")
    convert_chunks(os.path.join(SRC, "train.jsonl"), "train_parts")
    print("TERMINÉ")