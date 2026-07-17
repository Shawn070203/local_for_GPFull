"""Compute Mean Reciprocal Rank (MRR) scores to compare algorithm rankings across experiments."""

import pandas as pd

# Raw ranking data.
raw_data = {
    "LL": {"Similarity Vote": [4, 4, 1, 5], "Similarity Merge": [1, 1, 4, 1], "Max": [6, 4, 4, 4], "Most Visited": [6, 7, 7, 7], "Single Thread": [6, 7, 8, 8], "GPR2P": [2, 2, 1, 1], "GPR2P-EA": [3, 3, 1, 1], "Single Thread(8x)": [5, 6, 6, 6]},
    "MC": {"Similarity Vote": [6, 6, 6, 6], "Similarity Merge": [3, 3, 3, 3], "Max": [4, 4, 4, 5], "Most Visited": [8, 7, 7, 7], "Single Thread": [7, 8, 8, 8], "GPR2P": [1, 1, 1, 1], "GPR2P-EA": [1, 1, 1, 1], "Single Thread(8x)": [4, 5, 4, 6]},
    "PE": {"Similarity Vote": [6, 4, 7, 7], "Similarity Merge": [3, 3, 1, 1], "Max": [5, 6, 5, 5], "Most Visited": [7, 8, 5, 4], "Single Thread": [7, 7, 8, 8], "GPR2P": [1, 1, 3, 3], "GPR2P-EA": [1, 1, 2, 2], "Single Thread(8x)": [4, 5, 4, 6]},
    "RT": {"Similarity Vote": [5, 5, 4, 5], "Similarity Merge": [3, 3, 2, 2], "Max": [4, 4, 5, 4], "Most Visited": [7, 7, 7, 7], "Single Thread": [8, 8, 8, 8], "GPR2P": [1, 1, 1, 1], "GPR2P-EA": [2, 2, 3, 3], "Single Thread(8x)": [6, 6, 6, 6]},
    "WC": {"Similarity Vote": [4, 5, 4, 5], "Similarity Merge": [3, 3, 3, 3], "Max": [5, 4, 5, 4], "Most Visited": [7, 7, 7, 7], "Single Thread": [8, 8, 8, 8], "GPR2P": [1, 1, 1, 1], "GPR2P-EA": [2, 2, 2, 2], "Single Thread(8x)": [6, 6, 6, 6]},
    "NC": {"Similarity Vote": [5, 4, 5, 5], "Similarity Merge": [3, 3, 3, 3], "Max": [4, 4, 4, 4], "Most Visited": [7, 7, 7, 7], "Single Thread": [8, 8, 8, 8], "GPR2P": [1, 1, 1, 1], "GPR2P-EA": [2, 2, 2, 2], "Single Thread(8x)": [6, 6, 6, 6]}
}

# Compute the MRR for each experiment as the average of 1/rank.
exp_mrr = {exp: {alg: sum(1.0/r for r in ranks)/len(ranks) for alg, ranks in algs.items()} for exp, algs in raw_data.items()}

# Convert to a DataFrame with algorithms as rows and experiments as columns.
df = pd.DataFrame(exp_mrr)
df['Overall Average MRR'] = df.mean(axis=1)

print(df.round(4))
