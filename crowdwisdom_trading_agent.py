"""
CrowdWisdomTrading - CrewAI Agent (Part 2)

This script implements a CrewAI flow that:
- Uses a lightweight LLM call (litellm) as a keyword generator
- Searches X (Twitter) for recent tweets matching keywords
- Fetches user details and recent tweets to compute tweet counts in the last 14 days
- Filters users: followers > 5000 and tweets in last 14 days > 5
- Outputs results to JSON with processing stats
- Includes light-weight "guardrails" (validation checks) and logging

Requirements (pip):
  pip install crewai litellm requests python-dateutil tqdm

Environment variables required:
  X_BEARER_TOKEN    - Twitter/X API v2 Bearer Token
  LITELLM_API_KEY   - (if using litellm provider that requires a key)

Run:
  python crowdwisdomtrading_agent_part2.py

Notes:
- This is written to be straightforward and easy to run locally.
- Replace LLM and CrewAI pieces with your organization-specific config if needed.

"""

import os
import time
import json
import logging
from typing import List, Dict, Any
from datetime import datetime, timedelta, timezone
from dateutil import parser as date_parser
import requests
from tqdm import tqdm
from dotenv import load_dotenv

# --- Basic configuration & logging ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("crowdwisdom")

load_dotenv()
# --- Environment / Keys ---
X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY")  # optional

if not X_BEARER_TOKEN:
    logger.error("Please set X_BEARER_TOKEN environment variable with your Twitter/X Bearer Token.")
    raise SystemExit(1)

# --- Constants ---
MIN_FOLLOWERS = 5000
MIN_TWEETS_LAST_14_DAYS = 5
TWO_WEEKS = 14
OUTPUT_JSON = "output_filtered_users.json"
MAX_SEARCH_TWEETS_PER_KEYWORD = 10  # how many recent tweets per keyword to inspect

# --- Lightweight "Guardrails" (validation functions) ---

def validate_keyword_list(keywords: List[str]) -> List[str]:
    """Guardrail to ensure keywords are sensible and not empty."""
    if not keywords:
        raise ValueError("Keyword list is empty")
    cleaned = []
    for kw in keywords:
        s = kw.strip()
        if len(s) < 2:
            logger.warning(f"Dropping suspiciously short keyword: {repr(kw)}")
            continue
        cleaned.append(s)
    if not cleaned:
        raise ValueError("No valid keywords after cleaning")
    return cleaned


def validate_user_record(rec: Dict[str, Any]) -> bool:
    """Simple validations for final user record schema."""
    required = ["username", "url", "followers", "tweets_last_14d", "avg_posts_per_week"]
    for k in required:
        if k not in rec:
            logger.error(f"Record missing required field: {k}")
            return False
    return True

# --- LLM Keyword generator (using litellm client if available) ---
# We implement a fallback small prompt + heuristic in case litellm isn't configured.

try:
    # keep import local so script still runs if litellm not installed
    from litellm import Client as LiteClient
    LITELLM_AVAILABLE = True
except Exception:
    LITELLM_AVAILABLE = False


def generate_keywords_via_llm(prompt: str = None, n_keywords: int = 12) -> List[str]:
    """Use Hugging Face via litellm to suggest keywords. If not available, use a deterministic fallback list."""
    fallback = [
        "S&P 500", "NASDAQ", "Dow Jones", "Fed", "Federal Reserve",
        "interest rates", "inflation", "SPX", "stocks", "earnings",
        "market volatility", "options trading", "banking"
    ]

    if not LITELLM_AVAILABLE or not LITELLM_API_KEY:
        logger.warning("litellm or Hugging Face API key not available — using fallback keyword list")
        return fallback[:n_keywords]

    try:
        from litellm import completion

        user_prompt = prompt or (
            "Generate a concise list of keywords and phrases that financial creators use "
            "when posting about US markets (stocks, indexes, Fed, earnings, macro). "
            "Return only the keywords, separated by commas."
        )

        resp = completion(
            model="huggingface/google/flan-t5-base",   # you can swap for another HF model
            api_key=LITELLM_API_KEY,
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=256,
        )

        # Extract text
        text = resp["choices"][0]["message"]["content"].strip()

        # Split into keywords (comma or newline)
        parts = [p.strip(" -•\n\r\t") for p in text.replace("\r", "\n").split("\n") if p.strip()]
        if len(parts) == 1 and "," in parts[0]:
            parts = [p.strip() for p in parts[0].split(",") if p.strip()]

        return parts[:n_keywords] if parts else fallback[:n_keywords]

    except Exception as e:
        logger.exception("Hugging Face keyword generation failed — falling back")
        return fallback[:n_keywords]


# --- Twitter/X helper functions ---

TWITTER_API_BASE = "https://api.twitter.com/2"
HEADERS = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}


def search_recent_tweets(query: str, max_results: int = 100) -> Dict[str, Any]:
    """Search recent tweets matching query. Returns parsed JSON."""
    url = f"{TWITTER_API_BASE}/tweets/search/recent"
    params = {
        "query": query,
        "max_results": min(max_results, 100),
        "tweet.fields": "author_id,created_at,public_metrics",
    }
    r = requests.get(url, headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def get_user_by_id(user_id: str) -> Dict[str, Any]:
    url = f"{TWITTER_API_BASE}/users/{user_id}"
    params = {"user.fields": "username,public_metrics,verified,profile_image_url,description"}
    r = requests.get(url, headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def get_user_tweets_in_window(user_id: str, start_time: datetime, max_results: int = 100) -> List[Dict[str, Any]]:
    """Fetch up to max_results tweets for a user since start_time.
    Uses the /users/:id/tweets endpoint with start_time.
    """
    url = f"{TWITTER_API_BASE}/users/{user_id}/tweets"
    params = {
        "max_results": min(max_results, 100),
        "start_time": start_time.isoformat(),
        "tweet.fields": "created_at,public_metrics",
    }
    r = requests.get(url, headers=HEADERS, params=params, timeout=20)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    data = r.json()
    return data.get("data", [])

# --- Main pipeline ---

def compute_avg_posts_per_week(count_last_14d: int) -> float:
    return round((count_last_14d / 14.0) * 7.0, 2)


def run_pipeline(keywords: List[str] = None) -> Dict[str, Any]:
    stats = {
        "start_time": datetime.now(timezone.utc).isoformat(),
        "processing_seconds": None,
        "total_tweets_scanned": 0,
        "total_users_seen": 0,
        "total_users_meeting_followers": 0,
        "total_users_meeting_all_filters": 0,
    }

    t0 = time.time()

    # 1) Generate keywords if not provided
    if not keywords:
        keywords = generate_keywords_via_llm()
    keywords = validate_keyword_list(keywords)
    logger.info(f"Using {len(keywords)} keywords: {keywords}")

    # set window start time for 14 days ago
    window_start = datetime.now(timezone.utc) - timedelta(days=TWO_WEEKS)

    # containers
    candidate_users = {}

    # 2) For each keyword, search recent tweets and collect unique authors
    for kw in tqdm(keywords, desc="Searching keywords"):
        try:
            resp = search_recent_tweets(kw, max_results=MAX_SEARCH_TWEETS_PER_KEYWORD)
            tweets = resp.get("data", [])
            meta = resp.get("meta", {})
            stats["total_tweets_scanned"] += len(tweets)

            for t in tweets:
                author = t.get("author_id")
                if not author:
                    continue
                stats["total_users_seen"] += 1
                if author not in candidate_users:
                    candidate_users[author] = {"author_id": author, "example_tweet": t}
        except Exception as e:
            logger.exception(f"Failed searching tweets for keyword: {kw}")

    logger.info(f"Found {len(candidate_users)} unique candidate authors from tweets")

    # 3) For each candidate author, fetch profile and tweets in last 14 days
    results = []
    for uid, info in tqdm(candidate_users.items(), desc="Processing authors"):
        try:
            ujson = get_user_by_id(uid).get("data", {})
            if not ujson:
                continue
            followers = ujson.get("public_metrics", {}).get("followers_count", 0)
            stats["total_users_meeting_followers"] += 1 if followers >= MIN_FOLLOWERS else 0

            # fetch tweets in the last 14 days (max 100)
            tweets_14d = get_user_tweets_in_window(uid, window_start, max_results=100)
            tweets_count = 0
            for tw in tweets_14d:
                try:
                    # ensure created_at is within window (some APIs may return older tweets)
                    created = date_parser.parse(tw.get("created_at"))
                    if created >= window_start:
                        tweets_count += 1
                except Exception:
                    continue

            # Filter criteria
            meets_followers = followers >= MIN_FOLLOWERS
            meets_activity = tweets_count > MIN_TWEETS_LAST_14_DAYS

            if meets_followers and meets_activity:
                avg_week = compute_avg_posts_per_week(tweets_count)
                record = {
                    "username": ujson.get("username"),
                    "url": f"https://x.com/{ujson.get('username')}",
                    "followers": followers,
                    "tweets_last_14d": tweets_count,
                    "avg_posts_per_week": avg_week,
                    "verified": ujson.get("verified", False),
                    "profile_image": ujson.get("profile_image_url"),
                    "description": ujson.get("description", "")[:300],
                }

                # guardrail validate
                if not validate_user_record(record):
                    logger.warning(f"Record failed validation for user {uid}")
                    continue

                results.append(record)
                stats["total_users_meeting_all_filters"] += 1

        except Exception as e:
            logger.exception(f"Error processing user {uid}")

    t1 = time.time()
    stats["processing_seconds"] = round(t1 - t0, 2)
    stats["end_time"] = datetime.now(timezone.utc).isoformat()
    stats["total_candidates"] = len(candidate_users)

    output = {"stats": stats, "results": results}

    # 4) Save JSON
    try:
        with open(OUTPUT_JSON, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Saved output to {OUTPUT_JSON} with {len(results)} users")
    except Exception:
        logger.exception("Failed to save output JSON")

    return output


if __name__ == "__main__":
    # Example: allow user to pass comma-separated keywords via env var or CLI
    env_kw = os.getenv("CWT_KEYWORDS")
    kws = None
    if env_kw:
        kws = [k.strip() for k in env_kw.split(",") if k.strip()]

    out = run_pipeline(kws)
    # Provide short summary to stdout
    print(json.dumps({"summary": {"total_found": len(out.get('results', [])), "processing_seconds": out['stats']['processing_seconds']}}, indent=2))
