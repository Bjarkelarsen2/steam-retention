"""Byg modeldatasæt: features, churn-proxy og metadata til appen.

To designs:

1) Single-snapshot (Kaggle 2021 eller ét API-snapshot)
   churn = spilleren har ikke spillet i >= --inactive-days dage ved snapshot
           OG har spillet < --min-post-hours timer efter reviewet.
   Kun reviews der er mindst --min-age-days gamle tages med (højrecensurering).
   Features bruger KUN information kendt da reviewet blev skrevet.

2) Panel (to API-snapshots af de samme reviews, fx 6-8 uger imellem)
   churn = spilletid steg < --min-post-minutes mellem snapshot 1 og 2.
   Her må tilstanden ved snapshot 1 (recency, spilletid sidste 2 uger) bruges
   som features, fordi den er kendt på beslutningstidspunktet.

Eksempler:
    python build_dataset.py --snapshot data/raw/demo_snapshot.parquet
    python build_dataset.py --kaggle-csv steam_reviews.csv --apps 578080 271590 --out data/processed/dataset.parquet
    python build_dataset.py --snapshot data/raw/snap1.parquet --snapshot2 data/raw/snap2.parquet
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from aspects import ASPECTS, sensitive_hits, tag_aspects  # noqa: E402
from schema import CANONICAL_COLUMNS, KAGGLE_RENAME, KAGGLE_SNAPSHOT_TS  # noqa: E402

DAY = 86400


def read_any(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def load_kaggle(path, apps, language, max_per_app=None, chunksize=500_000):
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk = chunk.rename(columns=KAGGLE_RENAME)
        if apps:
            chunk = chunk[chunk["appid"].isin(apps)]
        if language != "all":
            chunk = chunk[chunk["language"] == language]
        if len(chunk):
            parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if max_per_app:
        df = df.sample(frac=1, random_state=0).groupby("appid").head(max_per_app)
    for c in CANONICAL_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df["snapshot_ts"] = KAGGLE_SNAPSHOT_TS
    # Kaggle-data har playtime i minutter; nogle mirrors har float - normalisér
    return df[CANONICAL_COLUMNS]


def game_past_negativity(df, window_days=30):
    """Andel negative reviews for samme spil i de foregående N dage (kun fortid)."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.sort_values("timestamp_created").groupby("appid"):
        t = pd.to_datetime(g["timestamp_created"], unit="s")
        neg = (~g["voted_up"].astype(bool)).astype(float)
        s = pd.Series(neg.values, index=t)
        # closed="left": udelukker det aktuelle review
        roll = s.rolling(f"{window_days}D", closed="left").mean()
        out.loc[g.index] = roll.values
    return out.fillna(out.mean())


def text_feats(text):
    text = text or ""
    letters = re.findall(r"[A-Za-z]", text)
    caps = sum(1 for ch in letters if ch.isupper())
    return {
        "review_len_log": np.log1p(len(text)),
        "n_exclaim": min(text.count("!"), 20),
        "caps_ratio": caps / len(letters) if letters else 0.0,
    }


def build(df, snap2=None, inactive_days=60, min_post_hours=2.0, min_age_days=None,
          min_post_minutes=60):
    df = df.copy()
    df = df[df["review"].notna() & (df["review"].astype(str).str.len() > 0)]
    num = ["author_playtime_forever", "author_playtime_at_review", "author_last_played",
           "author_playtime_last_two_weeks", "timestamp_created", "snapshot_ts",
           "author_num_reviews", "author_num_games_owned", "votes_up"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["voted_up", "steam_purchase", "received_for_free", "written_during_early_access"]:
        df[c] = df[c].map(lambda v: str(v).lower() in ("true", "1", "1.0")).astype(int)
    df = df.dropna(subset=["author_playtime_at_review", "timestamp_created"])

    # ---------- features kendt ved review-tidspunktet ----------
    asp = pd.DataFrame([tag_aspects(t) for t in df["review"]], index=df.index)
    txt = pd.DataFrame([text_feats(t) for t in df["review"]], index=df.index)
    df = pd.concat([df, asp, txt], axis=1)
    df["sensitive_terms"] = [", ".join(sensitive_hits(t)) for t in df["review"]]
    df["sensitive"] = (df["sensitive_terms"].str.len() > 0).astype(int)
    df["n_aspects"] = asp.sum(axis=1)
    df["playtime_at_review_log"] = np.log1p(df["author_playtime_at_review"] / 60)
    df["num_reviews_log"] = np.log1p(df["author_num_reviews"])
    df["games_owned_log"] = np.log1p(df["author_num_games_owned"])
    df["game_neg_share_30d"] = game_past_negativity(df)

    features = (["voted_up", "playtime_at_review_log", "num_reviews_log", "games_owned_log",
                 "steam_purchase", "received_for_free", "written_during_early_access",
                 "review_len_log", "n_exclaim", "caps_ratio", "sensitive", "n_aspects",
                 "game_neg_share_30d"] + [f"asp_{k}" for k in ASPECTS])
    if df["games_owned_log"].isna().all():
        features.remove("games_owned_log")  # det nye API returnerer ikke num_games_owned

    info = {}
    if snap2 is None:
        # ---------- single-snapshot proxy ----------
        min_age_days = min_age_days or inactive_days + 14
        age = (df["snapshot_ts"] - df["timestamp_created"]) / DAY
        before = len(df)
        df = df[age >= min_age_days].copy()
        post_h = (df["author_playtime_forever"] - df["author_playtime_at_review"]).clip(lower=0) / 60
        inactive = (df["snapshot_ts"] - df["author_last_played"]) / DAY
        df["post_review_hours"] = post_h
        df["days_inactive"] = inactive
        df["churn"] = ((inactive >= inactive_days) & (post_h < min_post_hours)).astype(int)
        df["churn_alt_inactive_only"] = (inactive >= inactive_days).astype(int)
        # survival-kolonner (til Kaplan-Meier / Cox som supplement)
        df["surv_duration_days"] = ((df["author_last_played"] - df["timestamp_created"]) / DAY).clip(lower=0)
        df["surv_event"] = df["churn_alt_inactive_only"]
        info = {"design": "single_snapshot", "inactive_days": inactive_days,
                "min_post_hours": min_post_hours, "min_age_days": min_age_days,
                "dropped_too_recent": int(before - len(df))}
    else:
        # ---------- panel ----------
        s2 = snap2[["recommendationid", "author_playtime_forever", "author_last_played", "snapshot_ts"]].copy()
        s2.columns = ["recommendationid", "pt_forever_t2", "last_played_t2", "snapshot_ts_t2"]
        s2["recommendationid"] = s2["recommendationid"].astype(str)
        df["recommendationid"] = df["recommendationid"].astype(str)
        before = len(df)
        df = df.merge(s2, on="recommendationid", how="inner")
        delta = pd.to_numeric(df["pt_forever_t2"]) - df["author_playtime_forever"]
        df["delta_playtime_min"] = delta
        df["churn"] = (delta < min_post_minutes).astype(int)
        df["recency_days_t1"] = (df["snapshot_ts"] - df["author_last_played"]) / DAY
        df["last2w_hours_t1"] = df["author_playtime_last_two_weeks"] / 60
        df["post_review_hours_t1"] = (df["author_playtime_forever"] - df["author_playtime_at_review"]).clip(lower=0) / 60
        df["review_age_days_t1"] = (df["snapshot_ts"] - df["timestamp_created"]) / DAY
        features += ["recency_days_t1", "last2w_hours_t1", "post_review_hours_t1", "review_age_days_t1"]
        info = {"design": "panel", "min_post_minutes": min_post_minutes,
                "missing_in_snapshot2": int(before - len(df)),
                "window_days": float(((df["snapshot_ts_t2"] - df["snapshot_ts"]) / DAY).median())}

    df["has_dev_response"] = df["developer_response"].fillna("").astype(str).str.len().gt(0).astype(int)
    info.update({"n": int(len(df)), "churn_rate": float(df["churn"].mean()), "features": features})
    return df, info


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--snapshot")
    src.add_argument("--kaggle-csv")
    ap.add_argument("--snapshot2")
    ap.add_argument("--apps", nargs="*", type=int)
    ap.add_argument("--language", default="english")
    ap.add_argument("--max-per-app", type=int)
    ap.add_argument("--inactive-days", type=int, default=60)
    ap.add_argument("--min-post-hours", type=float, default=2.0)
    ap.add_argument("--min-age-days", type=int)
    ap.add_argument("--min-post-minutes", type=int, default=60)
    ap.add_argument("--out", default="data/processed/dataset.parquet")
    args = ap.parse_args()

    if args.kaggle_csv:
        df = load_kaggle(args.kaggle_csv, args.apps, args.language, args.max_per_app)
    else:
        df = read_any(args.snapshot)
        if args.apps:
            df = df[df["appid"].isin(args.apps)]
        if args.language != "all":
            df = df[df["language"] == args.language]
    snap2 = read_any(args.snapshot2) if args.snapshot2 else None

    data, info = build(df, snap2, args.inactive_days, args.min_post_hours, args.min_age_days,
                       args.min_post_minutes)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data.to_parquet(args.out, index=False)
    with open(os.path.splitext(args.out)[0] + "_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({k: v for k, v in info.items() if k != "features"}, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
