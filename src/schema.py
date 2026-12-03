"""Fælles datastruktur for Steam-reviews.

Alle datakilder (Steam API-snapshot, Kaggle "Steam Reviews 2021", demo-data)
mappes til de samme kolonnenavne, så resten af pipelinen er ens.
"""

CANONICAL_COLUMNS = [
    "recommendationid",
    "appid",
    "app_name",
    "language",
    "review",
    "timestamp_created",
    "timestamp_updated",
    "voted_up",
    "votes_up",
    "votes_funny",
    "weighted_vote_score",
    "comment_count",
    "steam_purchase",
    "received_for_free",
    "written_during_early_access",
    "developer_response",
    "timestamp_dev_responded",
    "refunded",
    "author_steamid",
    "author_num_reviews",
    "author_num_games_owned",
    "author_playtime_forever",        # minutter, målt på snapshot-tidspunktet
    "author_playtime_last_two_weeks", # minutter, målt på snapshot-tidspunktet
    "author_playtime_at_review",      # minutter, målt da reviewet blev skrevet
    "author_last_played",             # unix-tid, målt på snapshot-tidspunktet
    "snapshot_ts",                    # unix-tid for hvornår data blev hentet
]

# Kaggle "najzeko/steam-reviews-2021" -> kanoniske navne
KAGGLE_RENAME = {
    "app_id": "appid",
    "review_id": "recommendationid",
    "recommended": "voted_up",
    "votes_helpful": "votes_up",
    "author.steamid": "author_steamid",
    "author.num_games_owned": "author_num_games_owned",
    "author.num_reviews": "author_num_reviews",
    "author.playtime_forever": "author_playtime_forever",
    "author.playtime_last_two_weeks": "author_playtime_last_two_weeks",
    "author.playtime_at_review": "author_playtime_at_review",
    "author.last_played": "author_last_played",
}

# Kaggle-datasættet blev scrapet med reviews frem til 23. jan. 2021.
KAGGLE_SNAPSHOT_TS = 1611360000  # 2021-01-23 00:00 UTC

# Felter, der først er kendt EFTER reviewet blev skrevet. De må ikke bruges
# som model-features i single-snapshot-designet (target leakage).
POST_REVIEW_FIELDS = [
    "author_playtime_forever",
    "author_playtime_last_two_weeks",
    "author_last_played",
    "timestamp_updated",
    "votes_up",
    "votes_funny",
    "weighted_vote_score",
    "comment_count",
    "developer_response",
    "timestamp_dev_responded",
    "refunded",
]
