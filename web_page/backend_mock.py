"""
backend_mock.py
---------------
Real backend using model_logic.py (TF-IDF pipeline over books_embedding_dataset.csv).
Public API consumed by the frontend tabs:
    get_quiz_questions()              → called once by quiz_tab at build time
    get_swipe_books(user_answers)     → called by swipe_tab when user clicks "Deal my stack"
    get_picks_from_swipe(answers, swipe_books) → called by recommendations_tab (swipe flow)
    get_final_ranking(answers, liked) → called by recommendations_tab (discover flow)
"""

import ast
import os
import re
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import model_logic as ml


# ─── Model initialisation (runs once at import time) ─────────────────────────
# Loads the CSV, builds numeric scores (ratings/pages proxy) and the TF-IDF
# matrix. This is the only moment the heavy computation happens; all query
# calls below reuse _vectorizer and _tfidf_mat in memory.
print("[model] Cargando dataset y construyendo índice TF-IDF…")
_df              = ml.load_and_clean(ml.DATA_PATH)
_numeric_scores  = ml.build_numeric_scores(_df)
_vectorizer, _tfidf_mat = ml.build_tfidf_matrix(_df)
print(f"[model] Listo. {len(_df):,} libros indexados.")

# Paleta de colores para las tarjetas del swipe
_COLORS = [
    "#7AB8C9", "#6B7A99", "#D97757", "#E89A52", "#5A9BB5",
    "#7AA67E", "#C9A472", "#D4A04A", "#D98AA8", "#4A4A5E",
    "#E8D27A", "#6B5B8A", "#8B7BA8", "#C47A5A", "#6B9E8A",
    "#A8C4C0", "#D4956A", "#7A9BB5", "#B8A090", "#5A7A6E",
]


# ─── Helpers internos ────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-z\s\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _score_query(query: str) -> np.ndarray:
    """
    Core scoring function — transforms a free-text query into a score vector
    over all books. Combines TF-IDF cosine similarity with numeric signals
    (ratings/length proxy) weighted by ml.ALPHA.
    Called by every public backend function that needs personalised results.
    """
    q_vec    = _vectorizer.transform([_clean(query)])
    text_sim = cosine_similarity(q_vec, _tfidf_mat).flatten()
    return ml.ALPHA * text_sim + (1 - ml.ALPHA) * _numeric_scores


def _parse_first_author(raw) -> str:
    try:
        lst = ast.literal_eval(str(raw))
        if isinstance(lst, list):
            for a in lst:
                a = str(a).strip()
                if a:
                    return a
    except Exception:
        pass
    return str(raw).strip("[]'\" ").split(",")[0].strip() or "Unknown"


def _row_to_book(df_row, color_idx: int) -> dict:
    """Convierte una fila del DataFrame al formato que espera la UI."""
    thumb = str(df_row["thumbnail"]) if pd.notna(df_row.get("thumbnail")) else None
    year  = int(df_row["published_year"]) if pd.notna(df_row.get("published_year")) else None
    raw_title = str(df_row["title"]).strip()
    title = raw_title[0].upper() + raw_title[1:] if raw_title else raw_title
    return {
        "id":          str(color_idx),
        "title":       title,
        "author":      _parse_first_author(df_row["authors"]),
        "year":        year,
        "description": str(df_row["description"]).strip()[:400],
        "color":       _COLORS[color_idx % len(_COLORS)],
        "thumbnail":   thumb,
    }


# ─── Quiz (no depende del modelo) ────────────────────────────────────────────

QUIZ_QUESTIONS = [
    {
        "question": "How do you want to feel when you close the book?",
        "options": [
            "Cozy and warm, like a hug",
            "Shaken, unable to sleep",
            "Thoughtful, slowly turning ideas",
            "Swept up in romance",
            "Adventurous, ready for more",
        ],
    },
    {
        "question": "Where do you read best?",
        "options": [
            "Curled up on the sofa with tea",
            "Late at night, lamp on",
            "On a train, watching the world go by",
            "On the beach or in the park",
            "Anywhere I can steal ten minutes",
        ],
    },
    {
        "question": "What kind of main character pulls you in?",
        "options": [
            "Someone quietly figuring themselves out",
            "Someone with a big secret",
            "Someone falling in love against the odds",
            "Someone solving an impossible problem",
            "Someone from a world that isn't ours",
        ],
    },
    {
        "question": "How much do you want to think while reading?",
        "options": [
            "I want to switch off completely",
            "A little — entertain me, surprise me",
            "Quite a lot — give me something to chew on",
            "Make me question everything",
        ],
    },
    {
        "question": "How long do you want to live in this book?",
        "options": [
            "A weekend — short and sharp",
            "A week or two — comfortable pace",
            "A month — let me really sink in",
            "Doesn't matter, length is the least of it",
        ],
    },
]


def get_quiz_questions():
    return QUIZ_QUESTIONS


# ─── Swipe books ─────────────────────────────────────────────────────────────

def get_swipe_books(user_answers: list) -> list:
    """
    FRONTEND CALL: swipe_tab → load_stack() → here.
    Concatenates all quiz answers into a single free-text query, scores every
    book with _score_query(), and returns the top-10 as card dicts.
    Each dict includes a 'reason' string shown on the swipe card.
    Falls back to pure numeric ranking when no quiz answers are available.
    """
    if not user_answers or not any(user_answers):
        # Sin quiz: devuelve los mejores por puntuación numérica
        top_idx = _numeric_scores.argsort()[::-1][:10]
    else:
        query   = " ".join(a for a in user_answers if a)
        scores  = _score_query(query)
        top_idx = scores.argsort()[::-1][:10]

    return [
        {**_row_to_book(_df.iloc[int(i)], int(i)), "reason": _RANK_REASONS[j % len(_RANK_REASONS)]}
        for j, i in enumerate(top_idx)
    ]


# ─── Final ranking ───────────────────────────────────────────────────────────

_RANK_REASONS = [
    "Matches the contemplative mood you described in the quiz.",
    "The pacing and emotional tone fit what you said you were looking for.",
    "A strong fit for someone who wants to switch off and be entertained.",
    "Echoes the kind of characters that pulled you in during the quiz.",
    "Right length and depth for the reading window you mentioned.",
    "Captures the atmosphere you said you enjoy most.",
    "A natural next read given the books you kept.",
    "Hits the balance of thoughtful and engaging you asked for.",
    "Has the slow-burn quality you seemed to gravitate toward.",
    "Wraps up the list with something a bit different — but still you.",
]


def get_picks_from_swipe(user_answers: list, swipe_books: list) -> list:
    """
    FRONTEND CALL: recommendations_tab → build_picks_html() → here (swipe flow).
    Builds a richer query from quiz answers + titles/descriptions of the 10
    swipe books, then returns the top-10 books NOT already seen in the swipe.
    This ensures Picks always shows a fresh set of recommendations.
    """
    if not swipe_books:
        return []

    parts = [a for a in (user_answers or []) if a]
    for b in swipe_books:
        parts.append(b.get("title", ""))
        desc = b.get("description", "")
        if desc:
            parts.append(desc[:150])

    query = " ".join(parts).strip()
    scores = _score_query(query) if query else _numeric_scores.copy()

    seen_titles = {b["title"].lower() for b in swipe_books}

    result = []
    for i in scores.argsort()[::-1]:
        row = _df.iloc[int(i)]
        if str(row["title"]).lower() not in seen_titles:
            result.append(_row_to_book(row, int(i)))
            if len(result) >= 10:
                break

    return [
        {**b, "reason": _RANK_REASONS[i % len(_RANK_REASONS)]}
        for i, b in enumerate(result)
    ]


def get_discover_books(moods: list, genres: list, authors: list, min_pages: int, max_pages: int) -> list:
    """
    FRONTEND CALL: discover_tab → find_and_navigate() → here.
    Builds a TF-IDF query from the selected mood/genre keywords,
    filters by page range (hard) and by author (hard, with fallback),
    and returns the top-10 scored books as card dicts.
    """
    parts = list(moods) + list(genres) + [a.split()[-1] for a in authors]
    query = " ".join(parts).strip()
    scores = _score_query(query) if query else _numeric_scores.copy()

    page_mask = (_df["page_count"] >= min_pages) & (_df["page_count"] <= max_pages)

    if authors:
        auth_lower = {a.lower() for a in authors}

        def _has_author(raw):
            try:
                lst = ast.literal_eval(str(raw))
                if isinstance(lst, list):
                    return any(str(a).strip().lower() in auth_lower for a in lst)
            except Exception:
                pass
            return str(raw).lower() in auth_lower

        author_mask = _df["authors"].apply(_has_author)
        mask = page_mask & author_mask
        if mask.sum() == 0:
            mask = page_mask
    else:
        mask = page_mask

    valid_idx = mask[mask].index.tolist() or list(range(len(_df)))
    top10 = sorted(((i, float(scores[i])) for i in valid_idx), key=lambda x: -x[1])[:10]
    return [_row_to_book(_df.iloc[i], i) for i, _ in top10]


def get_final_ranking(user_answers: list, liked_books: list) -> list:
    """
    FRONTEND CALL: recommendations_tab → build_picks_html() → here (discover flow).
    Takes the books already chosen by the Discover filters, scores them against
    the user's quiz query, re-sorts by relevance, and attaches a reason string.
    Unlike get_picks_from_swipe, it works with the input list as-is (no exclusion).
    """
    if not liked_books:
        return []

    if not user_answers or not any(user_answers):
        return [
            {**b, "reason": _RANK_REASONS[i % len(_RANK_REASONS)]}
            for i, b in enumerate(liked_books)
        ]

    query  = " ".join(a for a in user_answers if a)
    scores = _score_query(query)

    # Mapa título (minúsculas) → score del modelo
    title_score = {
        str(t).lower(): float(s)
        for t, s in zip(_df["title"], scores)
    }

    ranked = sorted(
        liked_books,
        key=lambda b: title_score.get(b["title"].lower(), 0.0),
        reverse=True,
    )

    return [
        {**b, "reason": _RANK_REASONS[i % len(_RANK_REASONS)]}
        for i, b in enumerate(ranked)
    ]
