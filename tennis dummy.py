# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 13:34:45 2026

@author: anwah
"""

import pandas as pd
import numpy as np
import unicodedata
import re

# Data

tennis = pd.read_csv("C:/Users/anwah/Downloads/Tennis matches_2026.csv")

# missig values removed

tennis = tennis[tennis["score"].notna()]

# Remove walkovers
tennis = tennis[~tennis["score"].str.contains("W/O", na=False)]

#Standardizing Player Names
def clean_name(name):

    if pd.isna(name):
        return np.nan

    name = str(name)

    # Remove accents
    name = unicodedata.normalize("NFKD", name)
    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    # Remove punctuation
    name = re.sub(r"[^A-Za-z0-9 ]", "", name)

    # Remove extra spaces
    name = re.sub(r"\s+", " ", name)

    return name.strip()

tennis["winner_name"] = tennis["winner_name"].apply(clean_name)
tennis["loser_name"] = tennis["loser_name"].apply(clean_name)


#Handling unranked players

# Largest existing rank
max_rank = int(
    max(
        tennis["winner_rank"].max(skipna=True),
        tennis["loser_rank"].max(skipna=True)
    )
)

unranked_rank = max_rank + 1

# Create unranked indicators
tennis["winner_unranked"] = tennis["winner_rank"].isna().astype(int)
tennis["loser_unranked"] = tennis["loser_rank"].isna().astype(int)

# Replace missing ranks
tennis["winner_rank"] = tennis["winner_rank"].fillna(unranked_rank)
tennis["loser_rank"] = tennis["loser_rank"].fillna(unranked_rank)

# Replace missing points
tennis["winner_rank_points"] = tennis["winner_rank_points"].fillna(0)
tennis["loser_rank_points"] = tennis["loser_rank_points"].fillna(0)


#Log Normalization

# Use regular log for rank
tennis["winner_rank_log"] = np.log(tennis["winner_rank"])
tennis["loser_rank_log"] = np.log(tennis["loser_rank"])

# Use log(1 + points)
tennis["winner_rank_points_log"] = np.log1p(tennis["winner_rank_points"])
tennis["loser_rank_points_log"] = np.log1p(tennis["loser_rank_points"])

# HAND BINARY 
# Left = 0
# Right = 1

hand_dict = {
    "R": 1,
    "L": 0
}

tennis["winner_hand_binary"] = tennis["winner_hand"].map(hand_dict)
tennis["loser_hand_binary"] = tennis["loser_hand"].map(hand_dict)

#WINNER / LOSER BINARY 

tennis["winner_binary"] = 1
tennis["loser_binary"] = 0


# features

model_tennis = tennis[
    [
        "tourney_id",
        "tourney_date",
        "surface",

        "winner_id",
        "winner_name",
        "winner_rank_log",
        "winner_rank_points_log",
        "winner_age",
        "winner_hand_binary",
        "winner_unranked",
        "winner_binary",

        "loser_id",
        "loser_name",
        "loser_rank_log",
        "loser_rank_points_log",
        "loser_age",
        "loser_hand_binary",
        "loser_unranked",
        "loser_binary"
    ]
].copy()

#Chronological sorting

model_tennis["tourney_date"] = pd.to_datetime(
    model_tennis["tourney_date"].astype(str),
    format="%Y%m%d"
)

model_tennis = model_tennis.sort_values("tourney_date")


# TRAIN / VALIDATION / TEST SPLIT
# TRAIN ON EARLIER MATCHES
# TEST ON LATER MATCHES

train_end = int(len(model_tennis) * 0.70)
valid_end = int(len(model_tennis) * 0.85)

train = model_tennis.iloc[:train_end]
validation = model_tennis.iloc[train_end:valid_end]
test = model_tennis.iloc[valid_end:]

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Test rows:", len(test))


#Save dataset

train.to_csv("tennis_train.csv", index=False)
validation.to_csv("tennis_validation.csv", index=False)
test.to_csv("tennis_test.csv", index=False)

print("Files saved successfully.")