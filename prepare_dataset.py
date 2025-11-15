import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------
# BINNING HELPERS
# --------------------------
speed_bins = np.arange(0, 120, 5)
acc_bins = np.arange(-15, 16, 3)

def bin_value(val, bins, prefix):
    idx = np.digitize([val], bins)[0] - 1
    idx = max(0, min(idx, len(bins) - 2))
    lo, hi = bins[idx], bins[idx + 1]
    return f"{prefix}_{int(lo)}_{int(hi)}"

def row_to_tokens(row):
    return [
        bin_value(row["v_Vel"], speed_bins, "SPD"),
        bin_value(row["v_Acc"], acc_bins, "ACC"),
        f"LANE_{int(row['Lane_ID'])}",
    ]

def build_sentences(df, window_frames=50):
    df = df.sort_values(["Vehicle_ID", "Frame_ID"])
    sentences = []

    for vid, g in df.groupby("Vehicle_ID"):
        toks = []
        for _, row in g.iterrows():
            toks.extend(row_to_tokens(row))

        for i in range(0, len(toks), window_frames * 3):
            chunk = toks[i:i + window_frames * 3]
            if len(chunk) < window_frames * 3:
                continue
            sentences.append(" ".join(chunk))

    return sentences

def load_and_prepare(path):
    # NGSIM trajectories-0750am-0805am.txt column names (18 cols)
    col_names = [
        "Vehicle_ID",         # 1
        "Frame_ID",           # 2
        "Total_Frames",       # 3
        "Global_Time",        # 4
        "Local_X",            # 5
        "Local_Y",            # 6
        "Global_X",           # 7
        "Global_Y",           # 8
        "v_Length",           # 9
        "v_Width",            # 10
        "v_Class",            # 11
        "v_Vel",              # 12  (vehicle velocity, ft/s)
        "v_Acc",              # 13  (vehicle acceleration, ft/s^2)
        "Lane_ID",            # 14
        "Preceding",          # 15
        "Following",          # 16
        "Spacing",            # 17
        "Headway",            # 18
    ]

    if str(path).endswith(".txt"):
        print("Loading TXT (whitespace-separated, no header)...")
        df = pd.read_csv(
            path,
            sep=r"\s+",        # whitespace separated
            header=None,       # no header row in file
            names=col_names,   # assign names
            engine="python",
        )
    else:
        print("Loading CSV...")
        df = pd.read_csv(path)

    print("Loaded:", len(df), "rows")
    print("Columns:", list(df.columns))

    # Keep only the columns we need downstream
    df = df[["Vehicle_ID", "Frame_ID", "v_Vel", "v_Acc", "Lane_ID"]]

    sentences = build_sentences(df)
    print("Generated", len(sentences), "sentences")

    return sentences

