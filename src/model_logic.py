"""
=============================================================================
  BOOK RECOMMENDATION SYSTEM
  End-to-end NLP pipeline: preprocessing → representation → similarity → ranking
=============================================================================

DATASET  : books_embedding_dataset.csv  (19,268 books, 17 columns)
APPROACH : Hybrid Content-Based Filtering
           ① TF-IDF (Bag-of-Words family)   – fast, interpretable baseline
           ② Sentence-Transformer embeddings – semantic deep-learning vectors
           ③ Numerical feature blending      – category specificity + author
                                               productivity + recency

COLUMN JUSTIFICATION
────────────────────
  USED:
  • title          – Most discriminative short signal; almost always present.
  • description    – Rich free text; main source of semantic meaning.
  • categories     – Genre / topic label; strongly constrains relevant neighbours.
                     Also used in hybrid boost as a *category-specificity score*:
                     books in niche genres (few titles) are scored higher because
                     they are harder to find — inverse-frequency weighting.
  • authors        – Author style is a proxy for reader preference ("more like X").
                     Also used in hybrid boost as an *author-productivity score*:
                     authors with more books in the catalogue signal an established
                     track record, making their titles more reliable recommendations.
  • published_year – Recency preference; used as a soft boost, not hard filter.

  DROPPED:
  • average_rating / ratings_count – Not present in this dataset.
  • isbn13 / isbn10 – Arbitrary identifiers; carry zero semantic information.
  • subtitle       – Mostly missing; useful text already captured by description.
  • thumbnail      – Image URL; irrelevant for text similarity.
  • page_count     – Weak genre proxy; not used to keep the model focused.

SIMILARITY METRIC CHOICE: Cosine Similarity
─────────────────────────────────────────────
  cos(u, v) = (u · v) / (‖u‖ · ‖v‖)

  Cosine similarity measures the *angle* between two vectors, not their magnitude.
  This is ideal for text because a long description shouldn't dominate a short one
  just by having more words.  Values range [0, 1] after L2 normalisation.

RANKING LOGIC
──────────────
  final_score = α * text_sim  +  (1-α) * hybrid_boost
  hybrid_boost = w_cat  * category_specificity_score
               + w_auth * author_productivity_score
               + w_year * norm_published_year
  Default: α = 0.70  (text similarity dominates; hybrid adjusts ties)
=============================================================================
"""

# ─── 0. IMPORTS ──────────────────────────────────────────────────────────────
import re
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# Try to import sentence-transformers (optional deep-learning backend)
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    print("[INFO] sentence-transformers not installed. Only TF-IDF mode will be available.")
    print("       Install with:  pip install sentence-transformers")


# ─── 1. CONFIGURATION ────────────────────────────────────────────────────────
DATA_PATH   = "dataset/books_embedding_dataset.csv"  # Path to the CSV file
TOP_N       = 10                 # Default number of recommendations
ALPHA       = 0.70               # Weight for text similarity vs. hybrid boost
W_CAT       = 0.40               # Weight for category_specificity within hybrid_boost
W_AUTH      = 0.35               # Weight for author_productivity  within hybrid_boost
W_YEAR      = 0.25               # Weight for published_year       within hybrid_boost
SBERT_MODEL = "all-MiniLM-L6-v2" # Lightweight but powerful Sentence Transformer


# ─── 2. DATA LOADING & CLEANING ──────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load the CSV and apply text cleaning.

    CLEANING STEPS JUSTIFIED:
    ① Lowercase         – "Fiction" == "fiction"; vocabulary collapse saves space.
    ② Remove HTML tags  – Some descriptions contain residual <b>, <br> tags.
    ③ Remove URLs       – http:// strings add noise, not meaning.
    ④ Remove special chars / digits – Punctuation like "...", em-dashes, ISBN
                          fragments clutter token space without semantic value.
                          (Exception: keep hyphens inside words, e.g. "sci-fi".)
    ⑤ Collapse whitespace – Normalise multiple spaces to one.
    ⑥ Fill NaN with ""  – Allows vectorisers to receive an empty string rather
                          than raising TypeError on None.

    We do NOT apply stemming/lemmatisation deliberately:
    • TF-IDF gains marginal accuracy with stemming at the cost of readability.
    • Sentence Transformers work on raw sub-word tokens; stemming would hurt them.
    """
    df = pd.read_csv(DATA_PATH )

    # Fill key text columns
    for col in ["title", "description", "categories", "authors"]:
        df[col] = df[col].fillna("")

    # Fill numeric columns with their medians (robust to outliers)
    for col in ["published_year"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    def clean_text(text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"<[^>]+>", " ", text)          # remove HTML tags
        text = re.sub(r"https?://\S+", " ", text)       # remove URLs
        text = re.sub(r"[^a-z\s\-]", " ", text)         # keep letters, spaces, hyphens
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df["clean_title"]       = df["title"].apply(clean_text)
    df["clean_description"] = df["description"].apply(clean_text)
    df["clean_categories"]  = df["categories"].apply(clean_text)
    df["clean_authors"]     = df["authors"].apply(clean_text)

    # ── COMPOSITE TEXT FIELD ──────────────────────────────────────────────────
    # We repeat title×3 and categories×2 to give them higher TF weight.
    # This mirrors domain knowledge: a book about "mystery" in its title/genre
    # should rank higher for a mystery query than one that mentions it once in desc.
    df["composite_text"] = (
        df["clean_title"]       + " " +
        df["clean_title"]       + " " +
        df["clean_title"]       + " " +
        df["clean_categories"]  + " " +
        df["clean_categories"]  + " " +
        df["clean_authors"]     + " " +
        df["clean_description"]
    )

    return df.reset_index(drop=True)


# ─── 3. NUMERICAL FEATURE NORMALISATION ──────────────────────────────────────

def build_numeric_scores(df: pd.DataFrame) -> np.ndarray:
    """
    Build a hybrid boost score from three engineered features:

    ① CATEGORY SPECIFICITY SCORE  (weight = W_CAT = 0.40)
    ───────────────────────────────────────────────────────
    Books in niche/rare categories are harder to discover and more
    precisely characterised by their genre label.  We use inverse
    frequency weighting — similar to IDF in TF-IDF:

        category_freq[c]  = count of books in category c
        raw_score[i]      = 1 / log(1 + category_freq[cat_i])

    A book tagged "young adult fiction" (5,000 books) gets a low score.
    A book tagged "icelandic poetry" (3 books) gets a high score.
    Rationale: niche categories are more discriminative signals, so
    surfacing them is a stronger recommendation signal.

    ② AUTHOR PRODUCTIVITY SCORE  (weight = W_AUTH = 0.35)
    ───────────────────────────────────────────────────────
    Authors with more books in the catalogue have an established track
    record, making recommendations from their back-catalogue more
    reliable.  We use a log-scaled count to avoid over-rewarding
    extremely prolific authors (e.g. James Patterson with 100+ books):

        author_count[a]  = number of books by author a in catalogue
        raw_score[i]     = log(1 + author_count[auth_i])

    Then Min-Max normalised to [0, 1].

    ③ PUBLISHED YEAR  (weight = W_YEAR = 0.25)
    ───────────────────────────────────────────
    A soft recency boost.  More recent books are slightly favoured
    to surface newer content, but older classics are not penalised
    heavily (log scale would be overkill; linear MinMax suffices).

    FINAL COMBINATION
    ─────────────────
    All three features are Min-Max normalised to [0, 1] so they are
    directly comparable with cosine similarity scores.

        hybrid_boost = W_CAT * cat_score + W_AUTH * auth_score + W_YEAR * year_score

    MinMaxScaler: x' = (x - min) / (max - min)
    """
    scaler = MinMaxScaler()

    # ── ① Category specificity ────────────────────────────────────────────────
    # Count how many books share each category string, then invert with log
    cat_freq = df["categories"].map(df["categories"].value_counts())
    cat_raw  = 1.0 / np.log1p(cat_freq.fillna(1).values)   # rare genre → higher score

    # ── ② Author productivity ─────────────────────────────────────────────────
    auth_freq = df["authors"].map(df["authors"].value_counts())
    auth_raw  = np.log1p(auth_freq.fillna(1).values)        # more books → higher score

    # ── ③ Published year ──────────────────────────────────────────────────────
    year_raw = df["published_year"].values.reshape(-1, 1)

    # Stack and normalise all three to [0, 1]
    matrix = np.column_stack([cat_raw, auth_raw, year_raw])
    normed  = scaler.fit_transform(matrix)                  # shape (N, 3)

    weights = np.array([W_CAT, W_AUTH, W_YEAR])
    return normed @ weights                                  # shape (N,)


# ─── 4a. TF-IDF REPRESENTATION ───────────────────────────────────────────────
#
# MATHEMATICAL BACKGROUND
# ───────────────────────
# TF(t, d)  = count of term t in document d / total terms in d
# IDF(t)    = log( (1 + N) / (1 + df(t)) ) + 1        [sklearn smoothed]
# TF-IDF(t, d) = TF(t, d) × IDF(t)
#
# Why it works: common words like "the", "a", "book" get low IDF (near 0),
# while rare but discriminative words like "dystopian" or "neuroscience" get
# high IDF.  The resulting vectors capture *what makes each book unique*.
#
# Hyperparameter choices:
#   min_df=2    – ignore terms appearing in only 1 book (likely typos/noise)
#   max_df=0.85 – ignore terms in >85 % of books (too generic to differentiate)
#   ngram_range=(1,2) – unigrams + bigrams capture "science fiction", "new york"
#   sublinear_tf=True – log(1+tf) dampens the effect of very frequent terms
# ─────────────────────────────────────────────────────────────────────────────

def build_tfidf_matrix(df: pd.DataFrame):
    """
    Returns the fitted TfidfVectorizer and the normalised TF-IDF matrix.
    Rows = books, columns = n-gram features.
    """
    vectorizer = TfidfVectorizer(
        min_df=2,
        max_df=0.85,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
    )
    matrix = vectorizer.fit_transform(df["composite_text"])
    return vectorizer, matrix


# ─── 4b. SENTENCE-TRANSFORMER EMBEDDINGS ─────────────────────────────────────
#
# MATHEMATICAL BACKGROUND
# ───────────────────────
# A Sentence Transformer is a fine-tuned BERT-like model that maps a sentence
# to a fixed-size dense vector (384-dim for MiniLM-L6) capturing *semantics*,
# not just term overlap.  Two sentences with the same meaning but different
# words will be close in cosine distance; TF-IDF would score them as unrelated.
#
# Training objective (SBERT): Siamese/triplet networks on NLI + STS datasets.
# The embedding e = mean_pool(BERT_last_hidden_states) followed by L2-norm.
#
# Trade-off vs TF-IDF:
#   ✔ Captures synonyms, paraphrases, abstract concepts
#   ✗ Slower to compute; requires ~80 MB model download
# ─────────────────────────────────────────────────────────────────────────────

def build_sbert_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Encode the composite text using a pretrained Sentence Transformer.
    Returns an (N, 384) float32 matrix.
    """
    model = SentenceTransformer(SBERT_MODEL)
    print(f"[SBERT] Encoding {len(df)} books … (first run downloads ~80 MB model)")
    embeddings = model.encode(
        df["composite_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2-normalise → cosine = dot product
    )
    return embeddings


# ─── 5. CORE RECOMMENDATION FUNCTION ─────────────────────────────────────────

def recommend(
    query: str,
    df: pd.DataFrame,
    text_matrix,                # TF-IDF sparse matrix or SBERT dense ndarray
    numeric_scores: np.ndarray,
    vectorizer=None,            # TfidfVectorizer (None for SBERT mode)
    top_n: int = TOP_N,
    mode: str = "tfidf",        # "tfidf" | "sbert"
) -> pd.DataFrame:
    """
    Given a free-text query, return the top_n most relevant books.

    SIMILARITY COMPUTATION
    ──────────────────────
    TF-IDF mode:
        q_vec    = vectorizer.transform([clean(query)])   # 1 × V sparse
        sim      = cosine_similarity(q_vec, text_matrix)  # 1 × N dense
    SBERT mode:
        q_emb    = model.encode([clean(query)], normalize=True)  # 1 × 384
        sim      = q_emb @ text_matrix.T                          # 1 × N
        (Dot product of L2-normalised vectors == cosine similarity)

    RANKING LOGIC
    ─────────────
    final_score[i] = ALPHA * sim[i]  +  (1 - ALPHA) * numeric_scores[i]

    α = 0.70 means text relevance drives 70 % of the ranking, while
    quality/popularity/recency adjust the final order within similar-scoring
    books.  This prevents a highly rated but unrelated book from being
    recommended.
    """
    # Clean the query exactly as we cleaned the book texts
    def clean_text(text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"https?://\S+", " ", text)
        text = re.sub(r"[^a-z\s\-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    clean_query = clean_text(query)

    # ── Compute text similarity ───────────────────────────────────────────────
    if mode == "tfidf":
        q_vec = vectorizer.transform([clean_query])
        text_sim = cosine_similarity(q_vec, text_matrix).flatten()
    else:  # sbert
        # text_matrix rows are already L2-normalised during encoding
        # We need access to the model here; it's stored in the global _sbert_model
        q_emb = _sbert_model.encode(
            [clean_query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        text_sim = (q_emb @ text_matrix.T).flatten()

    # ── Combine with numeric scores ───────────────────────────────────────────
    final_score = ALPHA * text_sim + (1 - ALPHA) * numeric_scores

    # ── Rank and return ───────────────────────────────────────────────────────
    top_indices = np.argsort(final_score)[::-1][:top_n]
    results = df.iloc[top_indices][
        ["title", "authors", "categories", "published_year"]
    ].copy()
    results["text_similarity"] = text_sim[top_indices].round(4)
    results["final_score"]     = final_score[top_indices].round(4)
    results = results.reset_index(drop=True)
    results.index += 1   # 1-based rank
    return results


def recommend_similar(
    book_title: str,
    df: pd.DataFrame,
    text_matrix,
    numeric_scores: np.ndarray,
    vectorizer=None,
    top_n: int = TOP_N,
    mode: str = "tfidf",
) -> pd.DataFrame:
    """
    Find books most similar to a given book title in the catalogue.

    Instead of encoding a user query, we use the *existing vector* for the
    target book as the query — this is the classic item-item CF variant for
    content-based systems.

    SIMILARITY COMPUTATION (item-item):
        sim[i] = cosine_similarity(v_target, v_i)
    where v_target is the pre-computed vector of the seed book.
    """
    # Find the seed book (case-insensitive partial match)
    mask = df["title"].str.lower().str.contains(book_title.lower(), na=False)
    matches = df[mask]
    if matches.empty:
        print(f"[!] No book found matching '{book_title}'. Try a different title.")
        return pd.DataFrame()

    seed_idx = matches.index[0]
    seed_title = df.loc[seed_idx, "title"]
    print(f"[INFO] Seed book found: «{seed_title}»")

    # ── Item-item similarity ──────────────────────────────────────────────────
    if mode == "tfidf":
        seed_vec = text_matrix[seed_idx]
        text_sim = cosine_similarity(seed_vec, text_matrix).flatten()
    else:
        seed_emb = text_matrix[seed_idx : seed_idx + 1]   # shape (1, 384)
        text_sim = (seed_emb @ text_matrix.T).flatten()

    # Exclude the seed book itself from recommendations
    text_sim[seed_idx] = -1

    final_score = ALPHA * text_sim + (1 - ALPHA) * numeric_scores

    top_indices = np.argsort(final_score)[::-1][:top_n]
    results = df.iloc[top_indices][
        ["title", "authors", "categories", "published_year"]
    ].copy()
    results["text_similarity"] = text_sim[top_indices].round(4)
    results["final_score"]     = final_score[top_indices].round(4)
    results = results.reset_index(drop=True)
    results.index += 1
    return results


# ─── 6. INTERACTIVE CLI ──────────────────────────────────────────────────────

def print_results(results: pd.DataFrame, header: str = "TOP RECOMMENDATIONS"):
    """Pretty-print the recommendation table."""
    if results.empty:
        return
    print(f"\n{'─'*70}")
    print(f"  {header}")
    print(f"{'─'*70}")
    pd.set_option("display.max_colwidth", 40)
    pd.set_option("display.width", 120)
    print(results.to_string())
    print(f"{'─'*70}\n")


def interactive_loop(df, tfidf_mat, sbert_mat, numeric_scores, vectorizer):
    """
    Simple REPL for exploring recommendations in the terminal.
    Commands:
      query <text>          – query-based recommendations  (TF-IDF)
      query_s <text>        – query-based recommendations  (SBERT, if available)
      similar <book title>  – book-to-book recommendations (TF-IDF)
      similar_s <title>     – book-to-book recommendations (SBERT, if available)
      quit                  – exit
    """
    print("\n" + "="*70)
    print("  BOOK RECOMMENDATION SYSTEM  |  Type 'help' for commands")
    print("="*70)

    while True:
        try:
            raw = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not raw:
            continue

        cmd, _, arg = raw.partition(" ")
        cmd = cmd.lower()

        if cmd in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        elif cmd == "help":
            print("""
  Commands:
    query   <text>     Query-based recommendations (TF-IDF)
    query_s <text>     Query-based recommendations (SBERT)
    similar  <title>   Books similar to a given title (TF-IDF)
    similar_s <title>  Books similar to a given title (SBERT)
    top                Show top-rated books overall
    quit               Exit
""")

        elif cmd == "query":
            if not arg:
                print("Usage: query <your query text>")
                continue
            results = recommend(arg, df, tfidf_mat, numeric_scores, vectorizer, mode="tfidf")
            print_results(results, f"QUERY (TF-IDF): \"{arg}\"")

        elif cmd == "query_s":
            if not SBERT_AVAILABLE or sbert_mat is None:
                print("[!] SBERT not available. Run with --sbert flag or install sentence-transformers.")
                continue
            results = recommend(arg, df, sbert_mat, numeric_scores, mode="sbert")
            print_results(results, f"QUERY (SBERT): \"{arg}\"")

        elif cmd == "similar":
            if not arg:
                print("Usage: similar <book title>")
                continue
            results = recommend_similar(arg, df, tfidf_mat, numeric_scores, vectorizer, mode="tfidf")
            print_results(results, f"SIMILAR TO (TF-IDF): \"{arg}\"")

        elif cmd == "similar_s":
            if not SBERT_AVAILABLE or sbert_mat is None:
                print("[!] SBERT not available.")
                continue
            results = recommend_similar(arg, df, sbert_mat, numeric_scores, mode="sbert")
            print_results(results, f"SIMILAR TO (SBERT): \"{arg}\"")

        elif cmd == "top":
            top = df.nlargest(TOP_N, "published_year")[
                ["title", "authors", "categories", "published_year"]
            ]
            top.index = range(1, len(top) + 1)
            print_results(top, "MOST RECENT BOOKS")

        else:
            print(f"Unknown command '{cmd}'. Type 'help' for available commands.")


# ─── 7. ENTRY POINT ──────────────────────────────────────────────────────────

# Global placeholder for SBERT model (needed inside recommend() for SBERT mode)
_sbert_model = None

def main():
    global _sbert_model

    use_sbert = "--sbert" in sys.argv
    data_path = DATA_PATH

    # Allow custom CSV path as first positional arg
    for arg in sys.argv[1:]:
        if not arg.startswith("--") and arg.endswith(".csv"):
            data_path = arg

    # ── Load & clean ─────────────────────────────────────────────────────────
    print(f"[1/4] Loading data from '{data_path}' …")
    df = load_and_clean(data_path)
    print(f"      {len(df)} books loaded.")

    # ── Numeric scores ────────────────────────────────────────────────────────
    print("[2/4] Building numerical feature scores …")
    numeric_scores = build_numeric_scores(df)

    # ── TF-IDF matrix ─────────────────────────────────────────────────────────
    print("[3/4] Building TF-IDF matrix …")
    vectorizer, tfidf_mat = build_tfidf_matrix(df)
    print(f"      Vocabulary size: {len(vectorizer.vocabulary_):,} n-grams")
    print(f"      Matrix shape   : {tfidf_mat.shape}")

    # ── SBERT embeddings (optional) ───────────────────────────────────────────
    sbert_mat = None
    if use_sbert:
        if SBERT_AVAILABLE:
            print("[4/4] Building Sentence-Transformer embeddings …")
            _sbert_model = SentenceTransformer(SBERT_MODEL)
            sbert_mat = build_sbert_matrix(df)
            print(f"      Embeddings shape: {sbert_mat.shape}")
        else:
            print("[4/4] --sbert flag set but sentence-transformers is not installed. Skipping.")
    else:
        print("[4/4] SBERT skipped (pass --sbert to enable).")

    # ── Demo recommendations ──────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  DEMO: TF-IDF recommendations")
    print("="*70)

    demo_queries = [
        "detective mystery crime thriller",
        "love romance historical",
        "science fiction space exploration",
    ]
    for q in demo_queries:
        r = recommend(q, df, tfidf_mat, numeric_scores, vectorizer, top_n=5, mode="tfidf")
        print_results(r, f'QUERY: "{q}"')

    demo_book = "Gilead"
    r = recommend_similar(demo_book, df, tfidf_mat, numeric_scores, vectorizer, top_n=5, mode="tfidf")
    print_results(r, f'SIMILAR TO: "{demo_book}"')

    # ── Interactive mode ──────────────────────────────────────────────────────
    interactive_loop(df, tfidf_mat, sbert_mat, numeric_scores, vectorizer)


if __name__ == "__main__":
    main()
