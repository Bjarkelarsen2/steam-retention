"""Hent Steam-reviews for et sæt spil via Steams Web API og gem som ét snapshot.

Bruger IUserReviewsService/GetAppReviews (erstatter det gamle
store.steampowered.com/appreviews-endpoint). Ifølge Steamworks-dokumentationen
er en API-nøgle valgfri; uden nøgle deles en lavere rate limit, og et kald der
rammer grænsen giver HTTP 429. Scriptet venter og prøver igen.

Eksempel (reviews skrevet de sidste 180 dage, engelsk):
    python fetch_reviews.py --appids 252490 230410 --days 180 --out data/raw/snap1.parquet

Panel-design (anbefalet): kør samme kommando igen 6-8 uger senere med
--start/--end sat til SAMME datointerval som første kørsel, og gem som snap2.
Så kan build_dataset.py måle faktisk spilletid mellem de to snapshots.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from schema import CANONICAL_COLUMNS  # noqa: E402

NEW_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
OLD_URL = "https://store.steampowered.com/appreviews/{appid}"
FILTER_RECENT = 1
REVIEW_TYPE_ALL = 0
PURCHASE_TYPE_ALL = 1


def _get(url, params, max_retries=6):
    delay = 2.0
    for _ in range(max_retries):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(delay)
            delay *= 2
            continue
        return r
    return r


def fetch_new(appid, start, end, language, key=None, sleep=1.0, max_pages=None):
    cursor, page = "*", 0
    while True:
        body = {
            "appid": appid,
            "filter": FILTER_RECENT,
            "languages": [language] if language != "all" else ["all"],
            "review_type": REVIEW_TYPE_ALL,
            "purchase_type": PURCHASE_TYPE_ALL,
            "num_per_page": 100,
            "cursor": cursor,
            "filter_offtopic_activity": False,
            "date_range_start": start,
            "date_range_end": end,
        }
        params = {"input_json": json.dumps(body)}
        if key:
            params["key"] = key
        r = _get(NEW_URL, params)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json().get("response", r.json())
        reviews = data.get("reviews", [])
        if not reviews:
            return
        yield from reviews
        new_cursor = data.get("cursor")
        page += 1
        if not new_cursor or new_cursor == cursor or (max_pages and page >= max_pages):
            return
        cursor = new_cursor
        time.sleep(sleep)


def fetch_old(appid, start, end, language, sleep=1.0, max_pages=None):
    """Fallback til det gamle endpoint (kan være lukket)."""
    cursor, page = "*", 0
    while True:
        params = {"json": 1, "filter": "recent", "language": language, "review_type": "all",
                  "purchase_type": "all", "num_per_page": 100, "cursor": cursor,
                  "filter_offtopic_activity": 0}
        r = _get(OLD_URL.format(appid=appid), params)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        data = r.json()
        reviews = data.get("reviews", [])
        if not reviews:
            return
        stop = False
        for rv in reviews:
            ts = rv.get("timestamp_created", 0)
            if ts > end:
                continue
            if ts < start:
                stop = True
                break
            yield rv
        page += 1
        new_cursor = data.get("cursor")
        if stop or not new_cursor or new_cursor == cursor or (max_pages and page >= max_pages):
            return
        cursor = new_cursor
        time.sleep(sleep)


def app_name(appid):
    try:
        r = requests.get("https://store.steampowered.com/api/appdetails",
                         params={"appids": appid, "filters": "basic"}, timeout=20)
        return r.json()[str(appid)]["data"]["name"]
    except Exception:
        return str(appid)


def flatten(rv, appid, name, snapshot_ts):
    a = rv.get("author", {}) or {}
    return {
        "recommendationid": str(rv.get("recommendationid")),
        "appid": appid,
        "app_name": name,
        "language": rv.get("language"),
        "review": rv.get("review", ""),
        "timestamp_created": rv.get("timestamp_created"),
        "timestamp_updated": rv.get("timestamp_updated"),
        "voted_up": bool(rv.get("voted_up")),
        "votes_up": rv.get("votes_up"),
        "votes_funny": rv.get("votes_funny"),
        "weighted_vote_score": float(rv.get("weighted_vote_score") or 0),
        "comment_count": rv.get("comment_count"),
        "steam_purchase": rv.get("steam_purchase"),
        "received_for_free": rv.get("received_for_free"),
        "written_during_early_access": rv.get("written_during_early_access"),
        "developer_response": rv.get("developer_response"),
        "timestamp_dev_responded": rv.get("timestamp_dev_responded"),
        "refunded": rv.get("refunded"),
        "author_steamid": str(a.get("steamid")),
        "author_num_reviews": a.get("num_reviews"),
        "author_num_games_owned": a.get("num_games_owned"),  # findes kun i det gamle endpoint
        "author_playtime_forever": a.get("playtime_forever"),
        "author_playtime_last_two_weeks": a.get("playtime_last_two_weeks"),
        "author_playtime_at_review": a.get("playtime_at_review"),
        "author_last_played": a.get("last_played"),
        "snapshot_ts": snapshot_ts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appids", nargs="+", type=int, required=True)
    ap.add_argument("--days", type=int, default=180, help="Reviews skrevet de sidste N dage")
    ap.add_argument("--start", help="YYYY-MM-DD (overstyrer --days)")
    ap.add_argument("--end", help="YYYY-MM-DD")
    ap.add_argument("--language", default="english")
    ap.add_argument("--key", default=os.environ.get("STEAM_API_KEY"))
    ap.add_argument("--max-pages", type=int, default=None, help="Loft pr. spil (100 reviews/side)")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    end = int(datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc).timestamp()) if args.end else int(now.timestamp())
    start = (int(datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc).timestamp())
             if args.start else int((now - timedelta(days=args.days)).timestamp()))
    snapshot_ts = int(now.timestamp())

    rows = []
    for appid in args.appids:
        name = app_name(appid)
        print(f"[{appid}] {name}: henter ...", flush=True)
        n = 0
        try:
            gen = fetch_new(appid, start, end, args.language, args.key, args.sleep, args.max_pages)
            for rv in gen:
                rows.append(flatten(rv, appid, name, snapshot_ts)); n += 1
        except RuntimeError as e:
            print(f"  nyt endpoint fejlede ({e}); prøver det gamle ...", flush=True)
            for rv in fetch_old(appid, start, end, args.language, args.sleep, args.max_pages):
                rows.append(flatten(rv, appid, name, snapshot_ts)); n += 1
        print(f"  {n} reviews", flush=True)

    df = pd.DataFrame(rows, columns=CANONICAL_COLUMNS).drop_duplicates("recommendationid")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Gemt {len(df)} reviews -> {args.out} (snapshot {now:%Y-%m-%d %H:%M} UTC)")


if __name__ == "__main__":
    main()
