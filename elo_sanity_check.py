import pandas as pd
v = pd.read_csv("final_validation.csv")
t = pd.read_csv("final_train.csv")

# 1. Higher-Elo player wins (expect ~62-70%; >85% means leakage)
x = v[v.elo_diff != 0]
print("Higher Elo won (val): %.1f%%" % (((x.elo_diff > 0) == (x.a_won == 1)).mean() * 100))
x = v[v.surf_elo_diff != 0]
print("Higher surface Elo won (val): %.1f%%" % (((x.surf_elo_diff > 0) == (x.a_won == 1)).mean() * 100))

# 2. Elo vs rank should be clearly related (negative: higher Elo <-> lower rank number)
print("corr(elo_diff, rank_log_diff): %.2f" % v.elo_diff.corr(v.rank_log_diff))

# 3. Ratings are near 1500 early in train, spread out later
t["month"] = t.tourney_date // 100
print(t.groupby("month").a_elo.std().iloc[[0, 3, 6, 12, -1]].round(1))

# 4. Matches played starts at 0 and only grows
print("min matches:", t[["a_matches", "b_matches"]].min().min(), " max:", v[["a_matches", "b_matches"]].max().max())