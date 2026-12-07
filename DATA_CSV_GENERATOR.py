import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/FaizKhan0/COMP-379-Project/HEAD/"
FILES = ["atp_matches_futures_2023.csv", "atp_matches_futures_2024.csv",
         "atp_matches_futures_2025.csv", "Tennis%20matches_2026.csv"]

# Warm-up years: used ONLY to build up Elo ratings and match counts before 2023.
# Their rows are never written to train/validation/test.
WARMUP_BASE = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/atp/"
WARMUP_FILES = ["atp_matches_futures_2020.csv", "atp_matches_futures_2021.csv",
                "atp_matches_futures_2022.csv"]


df = pd.concat([pd.read_csv(WARMUP_BASE + f, low_memory=False) for f in WARMUP_FILES] +
               [pd.read_csv(BASE + f, low_memory=False) for f in FILES], ignore_index=True)

df = df[df["score"].notna()]
df = df[~df["score"].str.contains("W/O")].copy()

df["surface"] = df["surface"].str.strip().str.capitalize()   # "clay" -> "Clay", "carpet" -> "Carpet"

# Round: ordered, so encoded as a number (R32=0 ... F=4). Only these five exist in 2023-2026.
# Computed early because the Elo loop needs it to process rounds in order.
ROUND_ORDER = {"R32": 0, "R16": 1, "QF": 2, "SF": 3, "F": 4}
df["round_num"] = df["round"].map(ROUND_ORDER)
bad = df["round_num"].isna()
if bad.any():
    print("WARNING: unexpected round values:", df.loc[bad, "round"].value_counts(dropna=False).to_dict())

season = df["tourney_id"].str[:4].astype(int)
is_train = (season >= 2023) & (season <= 2024)    # 2020-2022 are warm-up only


train_rows = df[is_train]
worst = max(train_rows["winner_rank"].max(), train_rows["loser_rank"].max()) + 1
age_fill = pd.concat([train_rows["winner_age"], train_rows["loser_age"]]).median()
# Tournament country is the 4th part of tourney_id, e.g. "2025-M-ITF-AUS-2025-007" -> "AUS"
tourney_country = df["tourney_id"].str.split("-").str[3]

for p in ["winner", "loser"]:
    df[p + "_unranked"] = df[p + "_rank"].isna().astype(int)
    df[p + "_rank_log"] = np.log(df[p + "_rank"].fillna(worst))
    df[p + "_points_log"] = np.log1p(df[p + "_rank_points"].fillna(0))
    df[p + "_age"] = df[p + "_age"].fillna(age_fill)
    df[p + "_left"] = (df[p + "_hand"] == "L").astype(int)      
    df[p + "_home"] = (df[p + "_ioc"] == tourney_country).astype(int)


# ---------- Elo ratings: each match uses only EARLIER matches ----------
def k_factor(n_matches):
    return 250 / (n_matches + 5) ** 0.4      # new players move fast, experienced players slowly

def expected(r_a, r_b):
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))

order = df.sort_values(["tourney_date", "tourney_id", "round_num"]).index

elo, n_all = {}, {}                  # player -> rating, player -> matches played
s_elo, n_surf = {}, {}               # (player, surface) -> rating / matches on that surface
rec = {c: [] for c in ["w_elo", "l_elo", "w_selo", "l_selo", "w_n", "l_n"]}

for w, l, s in zip(df.loc[order, "winner_id"], df.loc[order, "loser_id"], df.loc[order, "surface"]):
    ew, el = elo.get(w, 1500), elo.get(l, 1500)
    sw, sl = s_elo.get((w, s), 1500), s_elo.get((l, s), 1500)
    nw, nl = n_all.get(w, 0), n_all.get(l, 0)
    nsw, nsl = n_surf.get((w, s), 0), n_surf.get((l, s), 0)

    # 1. RECORD the pre-match values (these become the features)
    rec["w_elo"].append(ew);  rec["l_elo"].append(el)
    rec["w_selo"].append(sw); rec["l_selo"].append(sl)
    rec["w_n"].append(nw);    rec["l_n"].append(nl)

    # 2. THEN update with the result (winner scored 1, loser 0)
    p = expected(ew, el)
    elo[w] = ew + k_factor(nw) * (1 - p)
    elo[l] = el - k_factor(nl) * (1 - p)
    ps = expected(sw, sl)
    s_elo[(w, s)] = sw + k_factor(nsw) * (1 - ps)
    s_elo[(l, s)] = sl - k_factor(nsl) * (1 - ps)
    n_all[w], n_all[l] = nw + 1, nl + 1
    n_surf[(w, s)], n_surf[(l, s)] = nsw + 1, nsl + 1

df.loc[order, "winner_elo"]     = rec["w_elo"]
df.loc[order, "loser_elo"]      = rec["l_elo"]
df.loc[order, "winner_surf_elo"] = rec["w_selo"]
df.loc[order, "loser_surf_elo"]  = rec["l_selo"]
df.loc[order, "winner_matches"] = rec["w_n"]
df.loc[order, "loser_matches"]  = rec["l_n"]


# Swap only the 2023+ rows, with the same random draws as before warm-up was added,
# so A/B assignments match earlier runs exactly (warm-up rows are never saved anyway).
swap = np.zeros(len(df), dtype=bool)
keep = (season >= 2023).to_numpy()
swap[keep] = np.random.default_rng(42).random(keep.sum()) < 0.5
out = df[["tourney_id", "tourney_date", "surface"]].copy()
for col in ["id", "rank_log", "points_log", "age", "left", "unranked", "home", "elo", "surf_elo", "matches"]:
    w, l = df["winner_" + col].to_numpy(), df["loser_" + col].to_numpy()
    out["a_" + col] = np.where(swap, l, w)
    out["b_" + col] = np.where(swap, w, l)
out["a_won"] = (~swap).astype(int)

# Difference features: A minus B. Computed after the swap so the sign follows A, not the winner.
for col in ["rank_log", "points_log", "age", "home", "elo", "surf_elo"]:
    out[col + "_diff"] = out["a_" + col] - out["b_" + col]

# One-hot encode surface: one 0/1 column per surface. The original "surface" column is kept for
# per-surface breakdowns in evaluation; drop it from the features before training.
# The category list is fixed so train, validation and test always get the same columns.
SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
for s in SURFACES:
    out["surface_" + s] = (out["surface"] == s).astype(int)
unknown = ~out["surface"].isin(SURFACES)
if unknown.any():
    print("WARNING: unexpected surface values:", out.loc[unknown, "surface"].value_counts(dropna=False).to_dict())

# Tournament level: only 15 (M15) and 25 (M25) exist in 2023-2026.
out["is_M25"] = (df["tourney_level"] == 25).astype(int)   # 1 = M25, 0 = M15
bad = ~df["tourney_level"].isin([15, 25])
if bad.any():
    print("WARNING: unexpected tourney_level values:", df.loc[bad, "tourney_level"].value_counts(dropna=False).to_dict())

out["round_num"] = df["round_num"]
for name, mask in [("train", is_train), ("validation", season == 2025), ("test", season == 2026)]:
    part = out[mask].sort_values(["tourney_date", "tourney_id"])
    part.to_csv(f"final_{name}.csv", index=False)
    print(f"{name:10} {len(part):6} rows  {part.tourney_date.min()} to {part.tourney_date.max()}  A won {part.a_won.mean():.1%}")

v = out[(season == 2025) & (out.a_unranked == 0) & (out.b_unranked == 0) & (out.a_rank_log != out.b_rank_log)]
print(f"Higher-ranked player won (validation): {((v.a_rank_log < v.b_rank_log) == (v.a_won == 1)).mean():.1%} of {len(v)}")