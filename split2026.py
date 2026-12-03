import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/FaizKhan0/COMP-379-Project/HEAD/"
FILES = ["Tennis%20matches_2026.csv"]

df = pd.concat([pd.read_csv(BASE + f, low_memory=False) for f in FILES], ignore_index=True)

df = df[df["score"].notna()]
df = df[~df["score"].str.contains("W/O")].copy()

dates = df["tourney_date"].sort_values().to_numpy()
val_start = dates[int(len(dates) * 0.70)]
test_start = dates[int(len(dates) * 0.85)]
is_train = df["tourney_date"] < val_start
is_val = (df["tourney_date"] >= val_start) & (df["tourney_date"] < test_start)
is_test = df["tourney_date"] >= test_start


train_rows = df[is_train]
worst = max(train_rows["winner_rank"].max(), train_rows["loser_rank"].max()) + 1
age_fill = pd.concat([train_rows["winner_age"], train_rows["loser_age"]]).median()

for p in ["winner", "loser"]:
    df[p + "_unranked"] = df[p + "_rank"].isna().astype(int)
    df[p + "_rank_log"] = np.log(df[p + "_rank"].fillna(worst))
    df[p + "_points_log"] = np.log1p(df[p + "_rank_points"].fillna(0))
    df[p + "_age"] = df[p + "_age"].fillna(age_fill)
    df[p + "_left"] = (df[p + "_hand"] == "L").astype(int)          
    df[p + "_hand_unknown"] = (~df[p + "_hand"].isin(["L", "R"])).astype(int)

swap = np.random.default_rng(42).random(len(df)) < 0.5
out = df[["tourney_id", "tourney_date", "surface"]].copy()
for col in ["id", "rank_log", "points_log", "age", "left", "hand_unknown", "unranked"]:
    w, l = df["winner_" + col].to_numpy(), df["loser_" + col].to_numpy()
    out["a_" + col] = np.where(swap, l, w)
    out["b_" + col] = np.where(swap, w, l)
out["a_won"] = (~swap).astype(int)   

for name, mask in [("train", is_train), ("validation", is_val), ("test", is_test)]:
    part = out[mask].sort_values(["tourney_date", "tourney_id"])
    part.to_csv(f"final_{name}.csv", index=False)
    print(f"{name:10} {len(part):6} rows  {part.tourney_date.min()} to {part.tourney_date.max()}  A won {part.a_won.mean():.1%}")

v = out[is_val & (out.a_unranked == 0) & (out.b_unranked == 0) & (out.a_rank_log != out.b_rank_log)]
print(f"Higher-ranked player won (validation): {((v.a_rank_log < v.b_rank_log) == (v.a_won == 1)).mean():.1%} of {len(v)}")
