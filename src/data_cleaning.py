import pandas as pd
import numpy as np
import requests
import time
from rapidfuzz import process, fuzz

# =========================================================
# LOAD
# =========================================================

books_df = pd.read_csv("dataset/books.csv")
google_df = pd.read_csv("dataset/google_books_dataset.csv")

ORIGINAL_LEN = len(google_df)

# =========================================================
# HELPERS
# =========================================================

def normalize(x):
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

def ensure_list(x):

    if isinstance(x, list):
        return x

    if pd.isna(x) or x == "":
        return []

    return [str(x)]

def infer_category(title):

    t = normalize(title)

    if 'guide' in t or 'how to' in t:
        return ['self-help']

    if 'history' in t:
        return ['history']

    if 'science' in t:
        return ['science']

    return []

mood_keywords = {
    'dark': ['death', 'war', 'murder', 'crime', 'loss', 'betrayal', 'tragedy', 'grief', 'sinister', 'macabre', 'horror', 'revenge'],
    'inspiring': ['success', 'growth', 'achievement', 'motivation', 'triumph', 'hope', 'perseverance', 'courage', 'overcoming', 'resilience'],
    'romantic': ['love', 'relationship', 'heart', 'romance', 'passion', 'kiss', 'lovers', 'desire', 'marriage', 'soulmate', 'infatuation'],
    'adventurous': ['journey', 'quest', 'explore', 'adventure', 'expedition', 'discovery', 'voyage', 'epic', 'survival', 'frontier', 'escape'],
    'educational': ['guide', 'learn', 'introduction', 'study', 'history', 'science', 'theory', 'analysis', 'concept', 'textbook', 'nonfiction'],
    'thrilling': ['mystery', 'suspense', 'thriller', 'danger', 'espionage', 'conspiracy', 'detective', 'secrets', 'tension', 'plot-twist', 'stakes'],
    'funny': ['humor', 'comedy', 'hilarious', 'laugh', 'satire', 'witty', 'joke', 'parody', 'amusing', 'lighthearted'],
    'magical': ['magic', 'fantasy', 'witches', 'dragons', 'spells', 'wizard', 'supernatural', 'enchantment', 'myth', 'fairy-tale'],
    'melancholic': ['sadness', 'nostalgia', 'lonely', 'sorrow', 'heartbreak', 'regret', 'bittersweet', 'longing', 'tearjerker', 'gloomy'],
    'philosophical': ['meaning', 'existence', 'truth', 'ethics', 'thought', 'consciousness', 'morality', 'wisdom', 'reflection', 'society'],
    'futuristic': ['future', 'space', 'technology', 'alien', 'galaxy', 'cyberpunk', 'robot', 'dystopia', 'sci-fi', 'universe'],
    'cozy': ['cozy', 'tea', 'baking', 'small-town', 'comfort', 'peaceful', 'gentle', 'wholesome', 'healing', 'friendship']
}

def detect_mood(text):

    text = normalize(text)

    scores = {
        mood: sum(word in text for word in words)
        for mood, words in mood_keywords.items()
    }

    best = max(scores, key=scores.get)

    return best if scores[best] > 0 else 'neutral'

# =========================================================
# NORMALIZE ONCE
# =========================================================

books_cols = ['isbn13','isbn10','title','subtitle']
google_cols = ['isbn_13','isbn_10','title','subtitle']

for col in books_cols:
    books_df[col] = books_df[col].apply(normalize)

for col in google_cols:
    google_df[col] = google_df[col].apply(normalize)

# =========================================================
# BUILD KEYS
# =========================================================

books_df["key"] = (
    books_df["isbn13"] + "|" +
    books_df["isbn10"] + "|" +
    books_df["title"] + "|" +
    books_df["subtitle"]
)

google_df["key"] = (
    google_df["isbn_13"] + "|" +
    google_df["isbn_10"] + "|" +
    google_df["title"] + "|" +
    google_df["subtitle"]
)

# =========================================================
# MATCH HIERARCHY
# =========================================================

google_keys = set(google_df["key"])
isbn13_set = set(google_df["isbn_13"])
isbn10_set = set(google_df["isbn_10"])

exact_match = (
    books_df["key"].isin(google_keys)
    |
    books_df["isbn13"].isin(isbn13_set)
    |
    books_df["isbn10"].isin(isbn10_set)
)

# =========================================================
# FUZZY MATCH ONLY FOR BOOKS WITHOUT ISBNs
# =========================================================

unmatched = books_df[~exact_match].copy()

fuzzy_candidates = unmatched[
    (unmatched["isbn13"] == "") &
    (unmatched["isbn10"] == "")
].copy()

google_titles = google_df["title"].dropna().unique().tolist()

def fuzzy_exists(title, threshold=90):

    match = process.extractOne(
        title,
        google_titles,
        scorer=fuzz.ratio
    )

    return match and match[1] >= threshold

# =========================================================
# SAFE FUZZY MATCHING
# =========================================================

if len(fuzzy_candidates) > 0:

    fuzzy_candidates["fuzzy_match"] = (
        fuzzy_candidates["title"]
        .apply(fuzzy_exists)
    )

    fuzzy_matched_titles = set(
        fuzzy_candidates.loc[
            fuzzy_candidates["fuzzy_match"],
            "title"
        ]
    )

else:

    fuzzy_matched_titles = set()

missing_books = unmatched[
    ~unmatched["title"].isin(fuzzy_matched_titles)
].copy()

print("Books to append:", len(missing_books))

# =========================================================
# ALIGN SCHEMA
# =========================================================

mapping = {
    "title": "title",
    "subtitle": "subtitle",
    "authors": "authors",
    "published_date": "published_year",
    "description": "description",
    "page_count": "num_pages",
    "categories": "categories",
    "isbn_13": "isbn13",
    "isbn_10": "isbn10",
    "thumbnail": "thumbnail",
    "average_rating": "average_rating",
    "ratings_count": "ratings_count",
}

aligned = pd.DataFrame(columns=google_df.columns)

for target_col in google_df.columns:

    if target_col in mapping:

        source_col = mapping[target_col]

        if source_col in missing_books.columns:
            aligned[target_col] = missing_books[source_col]

        else:
            aligned[target_col] = None

    else:
        aligned[target_col] = None

# =========================================================
# MERGE
# =========================================================

df = pd.concat(
    [google_df, aligned],
    ignore_index=True
)

START_IDX = ORIGINAL_LEN



# =========================================================
# ENRICH ONLY NEW ROWS
# =========================================================

new_rows = df.loc[START_IDX:].copy()

# =========================================================
# BACKFILL MISSING PUBLICATION FIELDS (SAFE REPAIR LAYER)
# =========================================================

import requests
import time

def fetch_pub_data(isbn, title):
    try:
        if pd.notna(isbn) and isbn != "":
            url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{isbn}"
        else:
            url = f"https://www.googleapis.com/books/v1/volumes?q=intitle:{title}"

        r = requests.get(url, timeout=10).json()

        if "items" not in r:
            return None, None

        info = r["items"][0]["volumeInfo"]
        raw_date = info.get("publishedDate", None)

        if raw_date:
            year = str(raw_date)[:4]
        else:
            year = None

        return raw_date, year

    except:
        return None, None


# Ensure columns exist
if "published_date_full" not in df.columns:
    df["published_date_full"] = None

if "published_year" not in df.columns:
    df["published_year"] = None


# Only fill missing rows
mask = df["published_year"].isna() | df["published_date_full"].isna()

for idx in df[mask].index:
    isbn = df.at[idx, "isbn_13"]
    title = df.at[idx, "title"]

    full, year = fetch_pub_data(isbn, title)

    df.at[idx, "published_date_full"] = full
    df.at[idx, "published_year"] = year

    if idx % 100 == 0:
        print(f"Filled pub data at row {idx}")

    time.sleep(0.1)

# ---------------------------------------------------------
# BASIC CLEANING
# ---------------------------------------------------------

new_rows["authors"] = (
    new_rows["authors"]
    .fillna("Unknown")
)

new_rows["description"] = (
    new_rows["description"]
    .fillna("")
)

new_rows["page_count"] = pd.to_numeric(
    new_rows["page_count"],
    errors="coerce"
).fillna(100)

# ---------------------------------------------------------
# NORMALIZE TEXT
# ---------------------------------------------------------

text_cols = ['title','subtitle','authors','categories']

for col in text_cols:
    new_rows[col] = (
        new_rows[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

# ---------------------------------------------------------
# TITLE CLEAN
# ---------------------------------------------------------

new_rows["title_clean"] = (
    new_rows["title"]
    .str.replace(r'[^a-z0-9]', '', regex=True)
)

# ---------------------------------------------------------
# AUTHORS/CATEGORIES
# ---------------------------------------------------------

new_rows["authors"] = (
    new_rows["authors"]
    .apply(ensure_list)
)

new_rows["categories"] = np.where(
    (
        new_rows["categories"].isna()
    ) |
    (
        new_rows["categories"] == ""
    ),
    new_rows["title"].apply(infer_category),
    new_rows["categories"]
)

new_rows["categories"] = (
    new_rows["categories"]
    .apply(ensure_list)
)

# ---------------------------------------------------------
# LENGTH CATEGORY
# ---------------------------------------------------------

new_rows["length_category"] = pd.cut(
    new_rows["page_count"],
    bins=[0,150,400,10000],
    labels=['short','medium','long']
)

# ---------------------------------------------------------
# READING TIME
# ---------------------------------------------------------

new_rows["reading_time_fast"] = (
    new_rows["page_count"] / 30
).round(2)

new_rows["reading_time_slow"] = (
    new_rows["page_count"] / 20
).round(2)

# ---------------------------------------------------------
# COMBINED TEXT
# ---------------------------------------------------------

new_rows["combined_text"] = (
    new_rows["title"] + " " +
    new_rows["subtitle"].fillna("") + " " +
    new_rows["authors"].apply(
        lambda x: " ".join(x)
    ) + " " +
    new_rows["categories"].apply(
        lambda x: " ".join(x)
    ) + " " +
    new_rows["description"]
)

# ---------------------------------------------------------
# MOOD
# ---------------------------------------------------------

new_rows["mood"] = (
    new_rows["combined_text"]
    .apply(detect_mood)
)

# =========================================================
# PUBLICATION DATE RECOVERY
# =========================================================

def fetch_pub_data(isbn, title):

    try:

        if isbn:

            url = (
                f"https://www.googleapis.com/books/v1/volumes?q=isbn:{isbn}"
            )

        else:

            url = (
                f"https://www.googleapis.com/books/v1/volumes?q=intitle:{title}"
            )

        r = requests.get(url).json()

        if "items" not in r:
            return None, None

        raw_date = (
            r["items"][0]["volumeInfo"]
            .get("publishedDate")
        )

        if raw_date:
            year = raw_date[:4]
        else:
            year = None

        return raw_date, year

    except:
        return None, None

# books.csv publication year is authoritative
year_lookup = dict(
    zip(
        books_df["key"],
        books_df["published_year"]
    )
)

published_date_full = []
published_years = []

for idx, row in new_rows.iterrows():

    key = row["key"]

    authoritative_year = year_lookup.get(key)

    if pd.notna(authoritative_year):

        published_years.append(authoritative_year)
        published_date_full.append(str(authoritative_year))

        continue

    full_date, year = fetch_pub_data(
        row["isbn_13"],
        row["title"]
    )

    published_date_full.append(full_date)
    published_years.append(year)

    if idx % 100 == 0:
        print(f"Processed {idx}")

    time.sleep(0.1)

new_rows["published_date_full"] = published_date_full
new_rows["published_year"] = published_years

# =========================================================
# REASSEMBLE DATAFRAME SAFELY
# =========================================================

old_rows = df.iloc[:START_IDX].copy()

df = pd.concat(
    [old_rows, new_rows],
    ignore_index=True
)

# =========================================================
# DEDUPLICATION
# =========================================================

df = df.drop_duplicates(
    subset=[
        "isbn_13",
        "isbn_10",
        "title_clean"
    ],
    keep="first"
)

# =========================================================
# FINAL DATASET
# =========================================================

final_columns = [
    "title",
    "subtitle",
    "authors",
    "published_date_full",
    "published_year",
    "description",
    "page_count",
    "categories",
    "isbn_13",
    "isbn_10",
    "thumbnail",
    "title_clean",
    "length_category",
    "combined_text",
    "reading_time_fast",
    "reading_time_slow",
    "mood"
]

# -----------------------------
# DATE FIX
# -----------------------------

emb = df[final_columns].copy()
books = books_df
gbooks = google_df

# -----------------------------
# ISBN NORMALIZATION (SAFE)
# -----------------------------
def norm_isbn(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if x.endswith(".0"):
        x = x[:-2]
    x = "".join(c for c in x if c.isdigit() or c.upper() == "X")
    return x if x else np.nan

for df in [emb, books, gbooks]:
    for col in df.columns:
        if "isbn" in col.lower():
            df[col] = df[col].apply(norm_isbn)

# -----------------------------
# SAFE YEAR PARSER
# -----------------------------
def safe_year(x):
    dt = pd.to_datetime(x, errors="coerce")
    if not pd.isna(dt):
        return int(dt.year)

    s = str(x)
    for token in s.split():
        if token.isdigit() and len(token) == 4:
            return int(token)

    return np.nan


def safe_date(x):
    dt = pd.to_datetime(x, errors="coerce")
    return dt.date().isoformat() if not pd.isna(dt) else np.nan

books["published_year"] = books["published_year"].apply(safe_year)

gbooks["published_year"] = gbooks["published_date"].apply(safe_year)
gbooks["published_date_full"] = gbooks["published_date"].apply(safe_date)

# -----------------------------
# BUILD DICTIONARIES (NO MERGE = NO CRASH)
# -----------------------------

# books.csv lookup (higher priority)
books_map_year = (
    books.dropna(subset=["isbn13"])
          .drop_duplicates("isbn13")
          .set_index("isbn13")["published_year"]
          .to_dict()
)

# google books lookup (fallback)
gbooks_map_year = (
    gbooks.dropna(subset=["isbn_13"])
          .drop_duplicates("isbn_13")
          .set_index("isbn_13")["published_year"]
          .to_dict()
)

gbooks_map_date = (
    gbooks.dropna(subset=["isbn_13"])
          .drop_duplicates("isbn_13")
          .set_index("isbn_13")["published_date_full"]
          .to_dict()
)

# -----------------------------
# FILL EMBED DATASET
# -----------------------------
def fill_year(isbn):
    return books_map_year.get(isbn) or gbooks_map_year.get(isbn)

def fill_date(isbn):
    return gbooks_map_date.get(isbn)

emb["published_year"] = emb["isbn_13"].apply(fill_year)
emb["published_date_full"] = emb["isbn_13"].apply(fill_date)

final_df = emb.copy()

# =========================================================
# EXPORT
# =========================================================

final_df.to_csv(
    "datset/books_embedding_dataset.csv",
    index=False
)

print("Done.")
print("Original rows:", ORIGINAL_LEN)
print("Final rows:", len(final_df))
print("New rows added:", len(final_df) - ORIGINAL_LEN)