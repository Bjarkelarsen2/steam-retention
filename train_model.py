"""Træn churn-modeller, kalibrér, forklar og scor - output bruges af Streamlit-appen.

- Temporal split på timestamp_created: 60 % træning, 20 % kalibrering, 20 % test.
- Model A: logistisk regression (baseline, fortolkelig).
- Model B: LightGBM + tekst-risikoscore (TF-IDF-LR, out-of-fold på træning),
  isotonisk kalibreret på kalibreringssættet.
- Per-reviewer "main reasons" = top-3 SHAP-bidrag (LightGBM pred_contrib).

    python train_model.py --data data/processed/dataset.parquet --out models
"""
import argparse
import warnings
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from aspects import aspect_label  # noqa: E402
from cost import max_profit  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

FEATURE_LABELS = {
    "voted_up": "Anbefaler ikke spillet",
    "playtime_at_review_log": "Lav spilletid ved review",
    "num_reviews_log": "Få reviews skrevet (lav platform-engagement)",
    "games_owned_log": "Antal ejede spil",
    "steam_purchase": "Ikke købt på Steam",
    "received_for_free": "Fik spillet gratis",
    "written_during_early_access": "Skrevet i Early Access",
    "review_len_log": "Reviewets længde",
    "n_exclaim": "Mange udråbstegn",
    "caps_ratio": "Meget CAPS LOCK",
    "sensitive": "Følsomt indhold (refund/juridisk/ban)",
    "n_aspects": "Mange klagepunkter",
    "game_neg_share_30d": "Spillet har mange negative reviews lige nu",
    "text_risk": "Tekstens ordvalg (TF-IDF)",
    "recency_days_t1": "Lang tid siden sidst spillet",
    "last2w_hours_t1": "Lidt spilletid de sidste 2 uger",
    "post_review_hours_t1": "Lidt spilletid efter review",
    "review_age_days_t1": "Reviewets alder",
}

META_COLS = ["recommendationid", "appid", "app_name", "review", "voted_up", "votes_up",
             "timestamp_created", "author_playtime_at_review", "developer_response",
             "timestamp_dev_responded", "has_dev_response", "refunded", "sensitive_terms",
             "steam_purchase", "received_for_free", "churn"]


def label_for(feat):
    return aspect_label(feat) if feat.startswith("asp_") else FEATURE_LABELS.get(feat, feat)


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p))}


def calibration_bins(y, p, n=10):
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"], q=n, duplicates="drop")
    g = df.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True).to_dict(orient="list")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/dataset.parquet")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.data).sort_values("timestamp_created").reset_index(drop=True)
    with open(os.path.splitext(args.data)[0] + "_info.json") as f:
        info = json.load(f)
    feats = list(info["features"])
    y = df["churn"].values

    n = len(df)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    split = np.array(["train"] * i1 + ["calib"] * (i2 - i1) + ["test"] * (n - i2))
    tr, ca, te = split == "train", split == "calib", split == "test"

    # ---- tekst-risiko: TF-IDF + LR, out-of-fold på træning ----
    text = df["review"].fillna("").astype(str).values
    text_risk = np.zeros(n)
    skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    tr_idx = np.where(tr)[0]
    for a, b in skf.split(tr_idx, y[tr_idx]):
        vec = TfidfVectorizer(min_df=3, ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
        Xa = vec.fit_transform(text[tr_idx[a]])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Xa, y[tr_idx[a]])
        text_risk[tr_idx[b]] = m.predict_proba(vec.transform(text[tr_idx[b]]))[:, 1]
    vec = TfidfVectorizer(min_df=3, ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    text_lr = LogisticRegression(C=1.0, max_iter=2000).fit(vec.fit_transform(text[tr]), y[tr])
    text_risk[~tr] = text_lr.predict_proba(vec.transform(text[~tr]))[:, 1]
    df["text_risk"] = text_risk
    feats_b = feats + ["text_risk"]

    # ---- Model A: logistisk regression (baseline) ----
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=2000))
    lr.fit(df.loc[tr, feats], y[tr])
    p_lr_raw = lr.predict_proba(df[feats])[:, 1]
    iso_lr = IsotonicRegression(out_of_bounds="clip").fit(p_lr_raw[ca], y[ca])
    p_lr = np.clip(iso_lr.predict(p_lr_raw), 0.005, 0.995)

    # ---- Model B: LightGBM (eller LR-fallback) ----
    X = df[feats_b].astype(float)
    if lgb is not None:
        gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                 min_child_samples=40, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, reg_lambda=1.0, random_state=args.seed,
                                 verbose=-1)
        gbm.fit(X[tr], y[tr], eval_set=[(X[ca], y[ca])],
                callbacks=[lgb.early_stopping(50, verbose=False)])
        p_raw = gbm.predict_proba(X)[:, 1]
        contrib = gbm.predict(X, pred_contrib=True)[:, :-1]  # SHAP-værdier (log-odds)
        model_name = "LightGBM + tekst"
        importance = dict(zip(feats_b, np.abs(contrib[te]).mean(axis=0).round(4).tolist()))
    else:
        gbm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        p_raw = gbm.predict_proba(X)[:, 1]
        Z = gbm[:-1].transform(X)
        contrib = Z * gbm[-1].coef_[0]
        model_name = "Logistisk regression + tekst (LightGBM ikke installeret)"
        importance = dict(zip(feats_b, np.abs(contrib[te]).mean(axis=0).round(4).tolist()))
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw[ca], y[ca])
    p = np.clip(iso.predict(p_raw), 0.005, 0.995)

    # ---- per-reviewer årsager: top-3 positive bidrag ----
    reasons = []
    for row in contrib:
        idx = np.argsort(-row)[:3]
        reasons.append([(label_for(feats_b[j]), float(row[j])) for j in idx if row[j] > 0])
    for k in range(3):
        df[f"reason_{k+1}"] = [r[k][0] if len(r) > k else "" for r in reasons]
        df[f"reason_{k+1}_w"] = [r[k][1] if len(r) > k else 0.0 for r in reasons]

    df["p_churn"] = p
    df["p_churn_lr"] = p_lr
    df["split"] = split

    # ---- evaluering på out-of-time testsæt ----
    default_cost = {"V": 150.0, "gamma": 0.10, "c": 5.0, "d": 2.0}
    res = {
        "model_name": model_name,
        "design": info,
        "n": {"train": int(tr.sum()), "calib": int(ca.sum()), "test": int(te.sum())},
        "churn_rate": {"train": float(y[tr].mean()), "test": float(y[te].mean())},
        "test_metrics": {"LR (baseline)": metrics(y[te], p_lr[te]), model_name: metrics(y[te], p[te])},
        "calibration": {"LR (baseline)": calibration_bins(y[te], p_lr[te]), model_name: calibration_bins(y[te], p[te])},
        "importance": dict(sorted(importance.items(), key=lambda kv: -kv[1])),
        "default_cost": default_cost,
        "max_profit_default": {
            "LR (baseline)": max_profit(y[te], p_lr[te], **default_cost),
            model_name: max_profit(y[te], p[te], **default_cost),
        },
    }

    # ---- observationel indikation af gamma: developer response vs ingen ----
    neg = df[df["voted_up"] == 0].copy()
    if neg["has_dev_response"].sum() >= 20:
        neg["pt_q"] = pd.qcut(neg["author_playtime_at_review"].rank(method="first"), 4, labels=False)
        strat = neg.groupby(["pt_q", "has_dev_response"])["churn"].mean().unstack()
        w = neg["pt_q"].value_counts(normalize=True).sort_index()
        adj = float(((strat[0] - strat[1]) * w).sum()) if 1 in strat and 0 in strat else None
        res["dev_response"] = {
            "n_responded": int(neg["has_dev_response"].sum()), "n_negative": int(len(neg)),
            "churn_no_response": float(neg.loc[neg.has_dev_response == 0, "churn"].mean()),
            "churn_response": float(neg.loc[neg.has_dev_response == 1, "churn"].mean()),
            "diff_adjusted_playtime_quartiles": adj,
        }

    os.makedirs(args.out, exist_ok=True)
    keep = list(dict.fromkeys(META_COLS + feats_b + ["p_churn", "p_churn_lr", "split"]
                              + [f"reason_{k}" for k in (1, 2, 3)] + [f"reason_{k}_w" for k in (1, 2, 3)]))
    df[[c for c in keep if c in df.columns]].to_parquet(os.path.join(args.out, "scored.parquet"), index=False)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    joblib.dump({"lr": lr, "iso_lr": iso_lr, "gbm": gbm, "iso": iso, "tfidf": vec, "text_lr": text_lr,
                 "features": feats_b}, os.path.join(args.out, "models.joblib"))
    print(json.dumps(res["test_metrics"], indent=2))
    print("Max profit (default-parametre):", res["max_profit_default"])
    if "dev_response" in res:
        print("Developer response:", res["dev_response"])


if __name__ == "__main__":
    main()
