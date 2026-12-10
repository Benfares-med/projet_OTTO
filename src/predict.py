# src/predict.py : baseline (co-visitation + formule fixe), génère submission.csv
import polars as pl

cv = pl.read_parquet("covisit_top20.parquet").rename({"aid_right": "cand"})
print("covisit :", cv.shape, flush=True)

# 100 produits les plus populaires, pour compléter les listes incomplètes
pop = (pl.scan_parquet("train_parts/*.parquet")
         .group_by("aid").len().sort("len", descending=True)
         .head(100).collect()["aid"].to_list())

def predict_chunk(df):
    ev = (df.sort(["session", "ts"])
            .group_by("session", maintain_order=True).tail(20)
            .with_columns(
                pos=pl.int_range(pl.len()).over("session"),
                n=pl.len().over("session"),
                tw=pl.col("type").replace_strict({0: 1.0, 1: 6.0, 2: 3.0},
                                                 return_dtype=pl.Float64))
            .with_columns(ew=((pl.col("pos") + 1) / pl.col("n")) * pl.col("tw")))

    # produits déjà vus : score très élevé, ils passent en premier
    own = (ev.group_by(["session", "aid"])
             .agg((pl.col("ew").sum() * 1e6).alias("score")))

    # voisins de co-visitation
    cand = (ev.join(cv, on="aid")
              .with_columns((pl.col("ew") * pl.col("w")).alias("score"))
              .select("session", pl.col("cand").alias("aid"), "score"))

    return (pl.concat([own, cand.cast({"aid": own.schema["aid"]})])
              .group_by(["session", "aid"]).agg(pl.col("score").sum())
              .sort(["session", "score"], descending=[False, True])
              .group_by("session", maintain_order=True)
              .agg(pl.col("aid").head(20)))

if __name__ == "__main__":
    test = pl.read_parquet("test_parts/*.parquet")
    test = test.with_columns((pl.col("session") // 100_000).alias("g"))
    n_sessions = 0

    with open("submission.csv", "w") as out:
        out.write("session_type,labels\n")
        for sub in test.partition_by("g"):
            res = predict_chunk(sub.drop("g"))
            for sess, aids in res.iter_rows():
                aids = list(aids)
                if len(aids) < 20:
                    seen = set(aids)
                    aids += [a for a in pop if a not in seen][: 20 - len(aids)]
                s = " ".join(map(str, aids))
                out.write(f"{sess}_clicks,{s}\n{sess}_carts,{s}\n{sess}_orders,{s}\n")
                n_sessions += 1
            print("groupe", int(sub["g"][0]), "ok", flush=True)

    print("TERMINÉ :", n_sessions, "sessions")