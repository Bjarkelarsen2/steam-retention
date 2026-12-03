"""Generér et SYNTETISK demo-snapshot, så appen kan køres uden internet.

Spillene og teksterne er opdigtede. Brug det kun til at afprøve pipeline og
UI - aldrig til resultater i rapporten. Rigtige data hentes med
fetch_reviews.py eller indlæses fra Kaggle-CSV'en i build_dataset.py.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from schema import CANONICAL_COLUMNS  # noqa: E402

GAMES = {
    900001: "Ironclad Arena (DEMO)",
    900002: "Starfall Odyssey (DEMO)",
    900003: "Hollow Frontier (DEMO)",
    900004: "Neon Rally Online (DEMO)",
    900005: "Dungeon Syndicate (DEMO)",
}

NEG_PHRASES = {
    "bugs_crashes": ["The game crashes every other match.", "So many bugs since launch, it's basically unplayable.",
                     "Constant glitches and broken quests."],
    "performance": ["FPS drops to 20 on a 4070, terrible optimization.", "Stuttering and lag in every big fight."],
    "servers": ["Servers are down half the time and I keep getting disconnected.", "Ping is awful, the netcode is a joke."],
    "cheaters": ["Every lobby has cheaters with aimbot and the anti-cheat does nothing.", "Hackers everywhere in ranked."],
    "matchmaking_balance": ["Matchmaking puts me against people 50 levels higher.", "The latest nerf made my main useless, balance is a mess."],
    "monetization": ["Pure pay to win now, the battle pass is a cash grab.", "Microtransactions everywhere, greedy devs."],
    "content": ["Nothing to do after 20 hours, super repetitive grind.", "Same maps for a year, dead game."],
    "updates": ["The last update ruined the game, it used to be fun.", "Since the update everything feels worse."],
    "community": ["Toxic community, I get flamed every match."],
    "price_value": ["Not worth full price, wait for a sale.", "Overpriced for what you get."],
}
POS_PHRASES = ["Great game, I keep coming back with friends.", "Best co-op I've played this year.",
               "Devs listen and the updates are solid.", "Addictive gameplay loop, highly recommend.",
               "Beautiful world and fun progression.", "Solid shooter, smooth gunplay."]
SENSITIVE = ["I want a refund for this.", "This is a scam, I'm filing a chargeback.", "Got banned for no reason."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw/demo_snapshot.parquet")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    snapshot_ts = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp())
    day = 86400
    keys = list(NEG_PHRASES)
    rows = []
    for i in range(args.n):
        appid = int(rng.choice(list(GAMES)))
        game_neg_bias = {900001: 0.10, 900002: -0.05, 900003: 0.0, 900004: 0.15, 900005: 0.05}[appid]
        voted_up = rng.random() > (0.24 + game_neg_bias)
        created = snapshot_ts - int(rng.uniform(5, 365) * day)
        pt_review = int(np.exp(rng.normal(4.3 if voted_up else 4.0, 1.4)))  # minutter
        num_reviews = int(np.clip(np.exp(rng.normal(1.6, 1.1)), 1, 400))
        free = rng.random() < 0.06
        early = rng.random() < 0.08

        aspects = []
        if not voted_up:
            aspects = list(rng.choice(keys, size=rng.integers(1, 3), replace=False))
        elif rng.random() < 0.15:
            aspects = [rng.choice(keys)]
        parts = [rng.choice(NEG_PHRASES[a]) for a in aspects]
        if voted_up:
            parts = [rng.choice(POS_PHRASES)] + parts
        sens = (not voted_up) and rng.random() < 0.07
        if sens:
            parts.append(rng.choice(SENSITIVE))
        if rng.random() < 0.3:
            parts.append(rng.choice(["Honestly disappointed.", "Hope they fix it.", "10/10", "GG.", "Still playing though."]))
        text = " ".join(parts) if parts else rng.choice(POS_PHRASES)

        dev_resp = None
        dev_ts = None
        if (not voted_up) and appid in (900002, 900005) and rng.random() < 0.18:
            dev_ts = created + int(rng.uniform(0.5, 10) * day)
            dev_resp = "Thanks for the feedback - we're looking into this. Please reach out on our support page."

        # Sand (latent) churn-sandsynlighed
        z = (-0.4 + (1.3 if not voted_up else -0.6) - 0.35 * np.log1p(pt_review / 60)
             + 0.5 * ("servers" in aspects) + 0.6 * ("cheaters" in aspects) + 0.7 * ("monetization" in aspects)
             + 0.5 * ("content" in aspects) + 0.4 * ("updates" in aspects) - 0.2 * ("bugs_crashes" in aspects)
             + 0.6 * free + 0.8 * sens - 0.1 * np.log1p(num_reviews) + 2 * game_neg_bias
             - (0.5 if dev_resp else 0.0) + rng.normal(0, 0.6))
        churn = rng.random() < 1 / (1 + np.exp(-z))

        if churn:
            last_played = created + int(rng.uniform(0, 20) * day)
            post = int(rng.exponential(60))
        else:
            last_played = snapshot_ts - int(rng.uniform(0, 25) * day)
            post = int(rng.exponential(1500)) + 200
        last_played = min(last_played, snapshot_ts)
        last2w = int(rng.exponential(300)) if snapshot_ts - last_played < 14 * day else 0

        rows.append({
            "recommendationid": str(10_000_000 + i), "appid": appid, "app_name": GAMES[appid],
            "language": "english", "review": text, "timestamp_created": created,
            "timestamp_updated": created, "voted_up": bool(voted_up),
            "votes_up": int(rng.poisson(2 if voted_up else 5)), "votes_funny": int(rng.poisson(0.5)),
            "weighted_vote_score": float(rng.uniform(0.3, 0.9)), "comment_count": int(rng.poisson(0.4)),
            "steam_purchase": not free, "received_for_free": bool(free), "written_during_early_access": bool(early),
            "developer_response": dev_resp, "timestamp_dev_responded": dev_ts,
            "refunded": bool((not voted_up) and pt_review < 120 and rng.random() < 0.25),
            "author_steamid": str(76561198000000000 + int(rng.integers(0, 10**8))),
            "author_num_reviews": num_reviews, "author_num_games_owned": int(np.exp(rng.normal(4, 1))),
            "author_playtime_forever": pt_review + post, "author_playtime_last_two_weeks": last2w,
            "author_playtime_at_review": pt_review, "author_last_played": last_played,
            "snapshot_ts": snapshot_ts,
        })

    df = pd.DataFrame(rows, columns=CANONICAL_COLUMNS)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Demo-snapshot: {len(df)} SYNTETISKE reviews -> {args.out}")


if __name__ == "__main__":
    main()
