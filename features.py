import pandas as pd

STAGE_1 = [
    "a_rank_log", "b_rank_log",
    "a_points_log", "b_points_log",
    "a_age", "b_age",
    "a_left", "b_left",
    "a_unranked", "b_unranked",
    "surface_Hard", "surface_Clay", "surface_Grass", "surface_Carpet",
]

STAGE_2 = STAGE_1 + [
    "is_M25", "round_num",
    "a_home", "b_home",
    "rank_log_diff", "points_log_diff", "age_diff", "home_diff",
]

#STAGES = {1: STAGE_1, 2: STAGE_2}

#STAGES = {1: STAGE_1}

STAGE_3 = STAGE_2 + [
    "a_elo", "b_elo", "elo_diff",
    "a_surf_elo", "b_surf_elo", "surf_elo_diff",
    "a_matches", "b_matches",
]
STAGES = {1: STAGE_1, 2: STAGE_2, 3: STAGE_3}

def load(name):
    """name = 'train', 'validation' or 'test'"""
    return pd.read_csv(f"final_{name}.csv")

def get_X_y(df, stage=1):
    X = df[STAGES[stage]]
    y = df["a_won"]
    return X, y