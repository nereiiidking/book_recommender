"""
discover_tab.py  —  Tab 1: Discover
Book Buddy Finder (Marginalia) · Gradio port
"""

import ast
import hashlib

import gradio as gr
import pandas as pd
from backend_mock import get_discover_books

# ──────────────────────────────────────────────
# 1. CATÁLOGO  (cargado del dataset real)
# ──────────────────────────────────────────────

_GENRE_PRIORITY = [
    ("mystery",         "mystery"),
    ("thriller",        "mystery"),
    ("detective",       "mystery"),
    ("crime",           "mystery"),
    ("romance",         "romance"),
    ("science fiction", "scifi"),
    ("computers",       "scifi"),
    ("fantasy",         "fantasy"),
    ("biography",       "memoir"),
    ("autobiography",   "memoir"),
    ("self-help",       "nonfiction"),
    ("selfhelp",        "nonfiction"),
    ("history",         "nonfiction"),
    ("philosophy",      "nonfiction"),
    ("psychology",      "nonfiction"),
    ("business",        "nonfiction"),
    ("economics",       "nonfiction"),
    ("education",       "nonfiction"),
    ("cooking",         "nonfiction"),
    ("health",          "nonfiction"),
    ("religion",        "nonfiction"),
    ("political",       "nonfiction"),
    ("mathematics",     "nonfiction"),
    ("medical",         "nonfiction"),
    ("law",             "nonfiction"),
    ("science",         "nonfiction"),
    ("literary",        "literary"),
    ("poetry",          "literary"),
    ("drama",           "literary"),
    ("fiction",         "fiction"),
]

_CARD_COLORS = [
    "#7bbdd4","#6b7fa3","#d97b5a","#e09048","#5ba8c4",
    "#5a9e72","#b8956a","#c9a030","#d96080","#4a3f5c",
    "#d4b84a","#5c3f3f","#7a9e8a","#c47a5a","#8b5a7a",
    "#6b9e8a","#b87040","#4a7a9e","#9e7ab5","#7a9e5a",
]


def _pseudo_rating(title: str) -> float:
    h = int(hashlib.md5(title.encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
    return round(3.5 + (h % 1000) / 666.7, 1)


def _first_author(raw) -> str:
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


def _parse_genres(raw) -> list:
    genres = []
    try:
        lst = ast.literal_eval(str(raw))
        if isinstance(lst, list):
            cats = " ".join(str(c).lower() for c in lst)
            for keyword, genre in _GENRE_PRIORITY:
                if keyword in cats and genre not in genres:
                    genres.append(genre)
    except Exception:
        pass
    return genres if genres else ["fiction"]


def _load_real_books() -> list:
    try:
        df = pd.read_csv("dataset/books_embedding_dataset.csv")
    except FileNotFoundError:
        return []

    df = df[
        df["description"].notna() &
        (df["description"].str.len() > 100) &
        df["title"].notna() &
        df["authors"].notna() &
        df["page_count"].between(50, 1000)
    ].reset_index(drop=True)

    books = []
    for i, row in df.iterrows():
        mood   = str(row.get("mood", "neutral")).lower().strip()
        moods  = [mood] if mood and mood not in ("nan", "neutral") else []
        pages  = int(row["page_count"])  if pd.notna(row.get("page_count"))    else 300
        year   = int(row["published_year"]) if pd.notna(row.get("published_year")) else 2020
        raw_t  = str(row["title"]).strip()
        title  = raw_t[0].upper() + raw_t[1:] if raw_t else raw_t
        author = _first_author(row["authors"])
        desc   = str(row["description"]).strip()[:400]
        genres = _parse_genres(row.get("categories", "[]"))
        color  = _CARD_COLORS[i % len(_CARD_COLORS)]
        thumb  = str(row["thumbnail"]) if pd.notna(row.get("thumbnail")) else None
        books.append({
            "id":          str(i),
            "title":       title,
            "author":      author,
            "year":        year,
            "pages":       pages,
            "rating":      _pseudo_rating(title),
            "moods":       moods,
            "genres":      genres,
            "description": desc,
            "color":       color,
            "thumbnail":   thumb,
        })
    return books


BOOKS = _load_real_books()

# ──────────────────────────────────────────────
# 2. FILTROS  (key, imagen Unsplash, label, color overlay activo)
# ──────────────────────────────────────────────
MOODS = [
    ("adventurous",  "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=400&q=80",  "🧭 Adventurous",  "#004D20"),
    ("cozy",         "https://images.unsplash.com/photo-1544787219-7f47ccb76574?w=400&q=80",      "🫖 Cozy",         "#7C4A00"),
    ("dark",         "https://images.unsplash.com/photo-1519638399535-1b036603ac77?w=400&q=80",   "🌑 Dark",         "#0D0D0D"),
    ("educational",  "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=400&q=80",   "📚 Educational",  "#1A3A6E"),
    ("funny",        "https://images.unsplash.com/photo-1527224857830-43a7acc85260?w=400&q=80",   "😄 Funny",        "#8B6914"),
    ("futuristic",   "https://images.unsplash.com/photo-1446776811953-b23d57bd21aa?w=400&q=80",   "🚀 Futuristic",   "#001880"),
    ("inspiring",    "https://images.unsplash.com/photo-1471107340929-a87cd0f5b5f3?w=400&q=80",   "✨ Inspiring",    "#5C3800"),
    ("magical",      "https://images.unsplash.com/photo-1519751138087-5bf79df62d5b?w=400&q=80",   "🔮 Magical",      "#4A0070"),
    ("melancholic",  "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=400&q=80",   "🍂 Melancholic",  "#2A1A00"),
    ("philosophical","https://images.unsplash.com/photo-1516979187457-637abb4f9353?w=400&q=80",   "🌌 Philosophical","#1A1A6E"),
    ("romantic",     "https://images.unsplash.com/photo-1474552226712-ac0f0961a954?w=400&q=80",   "🌹 Romantic",     "#7C0040"),
    ("thrilling",    "https://images.unsplash.com/photo-1478720568477-152d9b164e26?w=400&q=80",   "🔪 Thrilling",    "#8B0000"),
]

GENRES = [
    ("fiction",    "https://images.unsplash.com/photo-1512820790803-83ca734da794?w=400&q=80", "Fiction",     "#003580"),
    ("literary",   "https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?w=400&q=80", "Literary",    "#3D0080"),
    ("mystery",    "https://images.unsplash.com/photo-aso1_2egzxc?w=400&q=80", "Mystery",     "#1A1A1A"),
    ("fantasy",    "https://images.unsplash.com/photo-1535666669445-e8c15cd2e7d9?w=400&q=80", "Fantasy",     "#004D15"),
    ("scifi",      "https://images.unsplash.com/photo-Yri8m2hNSAU?w=400&q=80", "Sci-Fi",      "#001880"),
    ("romance",    "https://images.unsplash.com/photo-AsahNlC0VhQ?w=400&q=80", "Romance",     "#7C0040"),
    ("memory",     "https://images.unsplash.com/photo-1455390582262-044cdead277a?w=400&q=80", "Memoir",      "#5C3800"),
    ("nonfiction", "https://images.unsplash.com/photo-1507842217343-583bb7270b66?w=400&q=80", "Non-fiction", "#004D35"),
]

# Limita a los 50 autores más frecuentes para que el checkbox sea manejable
_author_counts: dict[str, int] = {}
for _b in BOOKS:
    _author_counts[_b["author"]] = _author_counts.get(_b["author"], 0) + 1
AUTHORS = sorted(a for a, _ in sorted(_author_counts.items(), key=lambda x: -x[1])[:50])

# label visibles → clave interna usada por score_book
MOOD_CHOICES   = [label for _, _, label, _ in MOODS]
GENRE_CHOICES  = [label for _, _, label, _ in GENRES]
MOOD_KEY_MAP   = {label: key for key, _, label, _ in MOODS}
GENRE_KEY_MAP  = {label: key for key, _, label, _ in GENRES}

# ──────────────────────────────────────────────
# 3. HELPERS
# ──────────────────────────────────────────────
def label_for(pages):
    if pages < 250: return "Short read"
    if pages < 380: return "Medium read"
    if pages < 450: return "Long read"
    return "Epic read"

def score_book(book, moods, authors, genres, min_p, max_p):
    has_filters = bool(moods or authors or genres)
    if not has_filters:
        s = book["rating"] * 18
        if min_p <= book["pages"] <= max_p: s += 10
        return s
    s = 0.0
    if moods:  s += (sum(1 for m in moods  if m in book["moods"])  / len(moods))  * 45
    if genres: s += (sum(1 for g in genres if g in book["genres"]) / len(genres)) * 25
    if authors and book["author"] in authors: s += 20
    if min_p <= book["pages"] <= max_p: s += 10
    return s

def render_stars(r):
    f = int(r); h = 1 if (r-f) >= 0.5 else 0; e = 5-f-h
    return "★"*f + "½"*h + "☆"*e

def book_card_html(book, score):
    badge = f'<span class="match-badge">{round(score)}% match</span>' if score > 0 else ""
    stars = render_stars(book["rating"])
    ini   = "".join(w[0] for w in book["author"].split()[:2]).upper()
    c     = book["color"]
    thumb = book.get("thumbnail", "") or ""
    has_thumb = thumb and thumb not in ("nan", "None")
    img_tag = (
        f'<img src="{thumb}" '
        f'style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;z-index:0;" '
        f'onerror="this.style.display=\'none\'" loading="lazy">'
    ) if has_thumb else ""
    overlay = (
        '<div style="position:absolute;inset:0;'
        'background:linear-gradient(to bottom,rgba(0,0,0,0.08),rgba(0,0,0,0.65));'
        'z-index:1;pointer-events:none;"></div>'
    ) if has_thumb else ""
    cover_style = f'background:{c};' if has_thumb else f'background:linear-gradient(150deg,{c}ee,{c}99);'
    return f"""
    <article class="book-card">
      <div class="book-cover" style="{cover_style}">
        {img_tag}
        {overlay}
        <div class="cover-initials">{ini}</div>
        <div class="cover-title">{book["title"]}</div>
        {badge}
      </div>
      <div class="book-meta">
        <h3 class="book-title">{book["title"]}</h3>
        <p class="book-author">by {book["author"]} · {book["year"]}</p>
        <div class="book-stats">
          <span class="stars">{stars}</span>
          <span class="rating-num">{book["rating"]}</span>
          <span class="sep">·</span>
          <span>{book["pages"]} pp</span>
        </div>
        <p class="book-desc">{book["description"]}</p>
      </div>
    </article>"""

# ──────────────────────────────────────────────
# 4. GRIDS HTML — imagen de fondo real
# ──────────────────────────────────────────────
def mood_grid_html(selected):
    cards = ""
    for key, img_url, label, overlay_color in MOODS:
        active = key in selected
        if active:
            overlay = f"background:linear-gradient(160deg,{overlay_color}DD,{overlay_color}AA);"
            ring    = f"box-shadow:0 0 0 3px #fff, 0 0 0 5px {overlay_color};"
            scale   = "transform:scale(1.04) translateY(-4px);"
        else:
            overlay = "background:linear-gradient(160deg,rgba(0,0,0,0.35),rgba(0,0,0,0.55));"
            ring    = ""
            scale   = ""
        cards += f"""
        <button class="img-card" onclick="toggleMood('{key}')"
                style="background-image:url('{img_url}');{scale}{ring}"
                data-mood="{key}">
          <div class="img-overlay" style="{overlay}"></div>
          <span class="img-label">{label}</span>
        </button>"""
    return f'<div class="img-grid mood-img-grid" id="mood-grid">{cards}</div>'

def genre_grid_html(selected):
    cards = ""
    for key, img_url, label, overlay_color in GENRES:
        active = key in selected
        if active:
            overlay = f"background:linear-gradient(160deg,{overlay_color}DD,{overlay_color}AA);"
            ring    = f"box-shadow:0 0 0 3px #fff, 0 0 0 5px {overlay_color};"
            scale   = "transform:scale(1.04) translateY(-4px);"
        else:
            overlay = "background:linear-gradient(160deg,rgba(0,0,0,0.38),rgba(0,0,0,0.58));"
            ring    = ""
            scale   = ""
        cards += f"""
        <button class="img-card" onclick="toggleGenre('{key}')"
                style="background-image:url('{img_url}');{scale}{ring}"
                data-genre="{key}">
          <div class="img-overlay" style="{overlay}"></div>
          <span class="img-label">{label}</span>
        </button>"""
    return f'<div class="img-grid genre-img-grid" id="genre-grid">{cards}</div>'

# ──────────────────────────────────────────────
# 5. BÚSQUEDA
# ──────────────────────────────────────────────
def find_books(moods_str, authors_raw, genres_str, min_pages, max_pages):
    selected_moods   = [m for m in moods_str.split(",")  if m] if moods_str  else []
    selected_genres  = [g for g in genres_str.split(",") if g] if genres_str else []
    selected_authors = list(authors_raw or [])
    min_p, max_p     = int(min_pages), int(max_pages)

    scored = []
    for book in BOOKS:
        s = score_book(book, selected_moods, selected_authors, selected_genres, min_p, max_p)
        if s > 0: scored.append((book, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    top6 = scored[:6]

    if not top6:
        return '<div class="no-results">No books matched your filters.<br>Try broadening your selection 📚</div>'

    max_s = top6[0][1]
    cards = "".join(book_card_html(b, round((s/max_s)*100) if max_s else 0) for b, s in top6)
    return f"""
    <div class="results-header">
      <div class="results-title">Your reads.</div>
      <div class="results-sub">Showing {len(top6)} books · sorted by match</div>
    </div>
    <div class="results-grid">{cards}</div>"""

# ──────────────────────────────────────────────
# 6. CSS
# ──────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&family=DM+Sans:wght@300;400;500&display=swap');

:root {
  --bg:      #F4EFE6;
  --surface: #FDFAF5;
  --border:  #E5DDD3;
  --ink:     #000000;
  --muted:   #222222;
  --accent:  #B5652A;
  --radius:  14px;
  /* Sobreescribe las variables de tema internas de Gradio */
  --body-background-fill:         #F4EFE6 !important;
  --background-fill-primary:      #F4EFE6 !important;
  --background-fill-secondary:    #F4EFE6 !important;
  --block-background-fill:        #F4EFE6 !important;
  --panel-background-fill:        #F4EFE6 !important;
  --color-background-primary:     #F4EFE6 !important;
}

html, body {
  margin: 0 !important;
  padding: 0 !important;
  background: #F4EFE6 !important;
}

/* Todos los wrappers de Gradio, incluyendo el web component */
body, gradio-app, gradio-app > div,
.gradio-container, #root, .app, .contain, .main, .wrap {
  background: #F4EFE6 !important;
}

body, .gradio-container {
  font-family: 'DM Sans', sans-serif !important;
  color: var(--ink) !important;
}

/* Limita el ancho total y centra */
.gradio-container {
  max-width: 960px !important;
  margin: 0 auto !important;
  padding: 0 1.5rem !important;
  box-sizing: border-box !important;
}

/* Elimina padding lateral de los wrappers exteriores de Gradio */
.gradio-container > .main,
.gradio-container > .main > .contain {
  padding-left: 0 !important;
  padding-right: 0 !important;
}

footer { display: none !important; }

/* ── Header ── */
.discover-header {
  text-align: center;
  padding: 3rem 1rem 2rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 2.5rem;
}
.discover-header .eyebrow {
  display: inline-block;
  font-size: 0.68rem; font-weight: 500;
  letter-spacing: 0.25em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 1rem;
  border: 1px solid var(--accent); padding: 0.28rem 0.9rem; border-radius: 999px;
}
.discover-header h1 {
  font-family: 'Playfair Display', serif;
  font-size: clamp(2.6rem, 5vw, 4rem);
  font-weight: 400; color: var(--ink);
  margin: 0 0 0.6rem; line-height: 1.1;
}
.discover-header h1 em { font-style: italic; color: var(--accent); }
.discover-header p { color: #000; font-size: 0.95rem; font-weight: 300; }

/* ── Section ── */
.section-label {
  display: flex; align-items: center; gap: 0.7rem; margin-bottom: 1rem;
}
.section-number {
  font-size: 0.62rem; font-weight: 500; letter-spacing: 0.3em;
  text-transform: uppercase; color: #000;
  background: var(--border); padding: 0.18rem 0.48rem; border-radius: 4px;
}
.section-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.4rem; font-weight: 400; color: #000;
}
.section-divider { border: none; border-top: 1px solid var(--border); margin: 2rem 0; }

/* ── Image cards grid ── */
.img-grid {
  display: grid;
  gap: 0.75rem;
  width: 100%;
  box-sizing: border-box;
}
.mood-img-grid  { grid-template-columns: repeat(4, 1fr); }
.genre-img-grid { grid-template-columns: repeat(4, 1fr); }

@media(max-width: 700px) {
  .mood-img-grid  { grid-template-columns: repeat(3, 1fr); }
  .genre-img-grid { grid-template-columns: repeat(4, 1fr); }
}
@media(max-width: 480px) {
  .mood-img-grid  { grid-template-columns: repeat(2, 1fr); }
  .genre-img-grid { grid-template-columns: repeat(2, 1fr); }
}

.img-card {
  position: relative;
  aspect-ratio: 3/4;
  border-radius: var(--radius);
  border: none;
  overflow: hidden;
  cursor: pointer;
  background-size: cover;
  background-position: center;
  transition: transform 0.22s ease, box-shadow 0.22s ease;
  padding: 0;
  outline: none;
}
.img-card:hover {
  transform: scale(1.05) translateY(-4px) !important;
  box-shadow: 0 14px 36px rgba(28,23,17,0.28) !important;
  filter: brightness(1.05) !important;
}
.img-overlay {
  position: absolute;
  inset: 0;
  transition: background 0.22s ease;
  pointer-events: none;
}
.img-label {
  position: absolute;
  bottom: 0; left: 0; right: 0;
  padding: 0.6rem 0.5rem 0.7rem;
  text-align: center;
  font-family: 'DM Sans', sans-serif;
  font-size: 0.75rem;
  font-weight: 500;
  color: #ffffff !important;
  text-shadow: 0 1px 4px rgba(0,0,0,0.7);
  letter-spacing: 0.03em;
  background: linear-gradient(transparent, rgba(0,0,0,0.45));
  pointer-events: none;
}

/* ── Author checkboxes ── */
.author-wrap .gradio-checkbox-group,
.author-wrap .gradio-checkboxgroup {
  background: transparent !important; border: none !important; padding: 0 !important;
}
/* Oculta el label/leyenda del grupo de autor */
.author-wrap legend,
.author-wrap .label-wrap,
.author-wrap fieldset > legend,
.author-wrap .gradio-checkboxgroup > label { display: none !important; }
.author-wrap label {
  background: var(--surface) !important;
  border: 1.5px solid var(--border) !important;
  border-radius: 999px !important;
  padding: 0.38rem 1rem !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.83rem !important;
  color: var(--ink) !important;
  transition: all 0.18s !important;
  cursor: pointer !important;
}
.author-wrap label:hover { border-color: var(--accent) !important; }
.author-wrap label:has(input:checked) {
  background: var(--ink) !important;
  border-color: var(--ink) !important;
  color: #FDFAF5 !important;
}

/* ── Mood image-card checkboxes ── */
.mood-wrap .gradio-checkboxgroup, .mood-wrap fieldset, .mood-wrap .form {
  background: transparent !important; border: none !important;
  padding: 0 !important; box-shadow: none !important;
  overflow: visible !important;
}
.mood-wrap .wrap, .mood-wrap fieldset > div {
  display: grid !important;
  grid-template-columns: repeat(4, 1fr) !important;
  gap: 0.75rem !important; width: 100% !important;
  overflow: visible !important;
  padding: 6px !important;
}
.mood-wrap label {
  position: relative !important; aspect-ratio: 3/4 !important;
  border-radius: var(--radius) !important; overflow: hidden !important;
  cursor: pointer !important; background-size: cover !important;
  background-position: center !important;
  transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease !important;
  padding: 0 !important; margin: 0 !important; display: flex !important;
  align-items: flex-end !important; border: none !important;
  user-select: none !important; -webkit-user-select: none !important;
}
.mood-wrap label:focus, .mood-wrap label:focus-within { outline: none !important; }
.mood-wrap label input[type="checkbox"] {
  position: absolute !important; opacity: 0 !important;
  width: 1px !important; height: 1px !important; pointer-events: none !important;
}
.mood-wrap label > span {
  position: absolute !important; bottom: 0 !important;
  left: 0 !important; right: 0 !important;
  padding: 0.6rem 0.5rem 0.7rem !important; text-align: center !important;
  font-size: 0.72rem !important; font-weight: 500 !important;
  color: #fff !important; text-shadow: 0 1px 4px rgba(0,0,0,0.7) !important;
  background: linear-gradient(transparent, rgba(0,0,0,0.5)) !important;
  letter-spacing: 0.03em !important;
  pointer-events: none !important; user-select: none !important;
}
.mood-wrap label:nth-of-type(1)  { background-image: url('https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=400&q=80'); }
.mood-wrap label:nth-of-type(2)  { background-image: url('https://images.unsplash.com/photo-1544787219-7f47ccb76574?w=400&q=80'); }
.mood-wrap label:nth-of-type(3)  { background-image: url('https://images.unsplash.com/photo-1519638399535-1b036603ac77?w=400&q=80'); }
.mood-wrap label:nth-of-type(4)  { background-image: url('https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=400&q=80'); }
.mood-wrap label:nth-of-type(5)  { background-image: url('https://images.unsplash.com/photo-1527224857830-43a7acc85260?w=400&q=80'); }
.mood-wrap label:nth-of-type(6)  { background-image: url('https://images.unsplash.com/photo-1446776811953-b23d57bd21aa?w=400&q=80'); }
.mood-wrap label:nth-of-type(7)  { background-image: url('https://images.unsplash.com/photo-1471107340929-a87cd0f5b5f3?w=400&q=80'); }
.mood-wrap label:nth-of-type(8)  { background-image: url('https://images.unsplash.com/photo-1519751138087-5bf79df62d5b?w=400&q=80'); }
.mood-wrap label:nth-of-type(9)  { background-image: url('https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=400&q=80'); }
.mood-wrap label:nth-of-type(10) { background-image: url('https://images.unsplash.com/photo-1516979187457-637abb4f9353?w=400&q=80'); }
.mood-wrap label:nth-of-type(11) { background-image: url('https://images.unsplash.com/photo-2PODhmrvLik?w=400&q=80'); }
.mood-wrap label:nth-of-type(12) { background-image: url('https://images.unsplash.com/photo-1478720568477-152d9b164e26?w=400&q=80'); }
.mood-wrap label:hover {
  transform: scale(1.05) translateY(-4px) !important;
  box-shadow: 0 14px 36px rgba(28,23,17,0.28) !important;
  filter: brightness(1.05) !important;
}
.mood-wrap label:has(input:checked) {
  transform: scale(1.04) translateY(-4px) !important;
  box-shadow: 0 14px 36px rgba(28,23,17,0.28) !important;
  outline: none !important;
}
.mood-wrap label:has(input:checked)::after {
  content: '✓';
  position: absolute !important;
  top: 8px !important; right: 8px !important;
  width: 22px !important; height: 22px !important;
  background: #000 !important; color: #fff !important;
  border-radius: 50% !important;
  font-size: 13px !important; font-weight: 700 !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
  pointer-events: none !important;
  line-height: 1 !important; text-align: center !important;
  z-index: 10 !important;
}

/* ── Genre image-card checkboxes ── */
.genre-wrap .gradio-checkboxgroup, .genre-wrap fieldset, .genre-wrap .form {
  background: transparent !important; border: none !important;
  padding: 0 !important; box-shadow: none !important;
  overflow: visible !important;
}
.genre-wrap .wrap, .genre-wrap fieldset > div {
  display: grid !important;
  grid-template-columns: repeat(4, 1fr) !important;
  gap: 0.75rem !important; width: 100% !important;
  overflow: visible !important;
  padding: 6px !important;
}
.genre-wrap label {
  position: relative !important; aspect-ratio: 3/4 !important;
  border-radius: var(--radius) !important; overflow: hidden !important;
  cursor: pointer !important; background-size: cover !important;
  background-position: center !important;
  transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease !important;
  padding: 0 !important; margin: 0 !important; display: flex !important;
  align-items: flex-end !important; border: none !important;
  user-select: none !important; -webkit-user-select: none !important;
}
.genre-wrap label:focus, .genre-wrap label:focus-within { outline: none !important; }
.genre-wrap label input[type="checkbox"] {
  position: absolute !important; opacity: 0 !important;
  width: 1px !important; height: 1px !important; pointer-events: none !important;
}
.genre-wrap label > span {
  position: absolute !important; bottom: 0 !important;
  left: 0 !important; right: 0 !important;
  padding: 0.6rem 0.5rem 0.7rem !important; text-align: center !important;
  font-size: 0.75rem !important; font-weight: 500 !important;
  color: #fff !important; text-shadow: 0 1px 4px rgba(0,0,0,0.7) !important;
  background: linear-gradient(transparent, rgba(0,0,0,0.5)) !important;
  letter-spacing: 0.03em !important;
  pointer-events: none !important; user-select: none !important;
}
.genre-wrap label:nth-of-type(1) { background-image: url('https://images.unsplash.com/photo-1512820790803-83ca734da794?w=400&q=80'); }
.genre-wrap label:nth-of-type(2) { background-image: url('https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?w=400&q=80'); }
.genre-wrap label:nth-of-type(3) { background-image: url('https://images.unsplash.com/photo-aso1_2egzxc?w=400&q=80'); }
.genre-wrap label:nth-of-type(4) { background-image: url('https://images.unsplash.com/photo-1535666669445-e8c15cd2e7d9?w=400&q=80'); }
.genre-wrap label:nth-of-type(5) { background-image: url('https://images.unsplash.com/photo-Yri8m2hNSAU?w=400&q=80'); }
.genre-wrap label:nth-of-type(6) { background-image: url('https://images.unsplash.com/photo-AsahNlC0VhQ?w=400&q=80'); }
.genre-wrap label:nth-of-type(7) { background-image: url('https://images.unsplash.com/photo-1455390582262-044cdead277a?w=400&q=80'); }
.genre-wrap label:nth-of-type(8) { background-image: url('https://images.unsplash.com/photo-1507842217343-583bb7270b66?w=400&q=80'); }
.genre-wrap label:hover {
  transform: scale(1.05) translateY(-4px) !important;
  box-shadow: 0 14px 36px rgba(28,23,17,0.28) !important;
  filter: brightness(1.05) !important;
}
.genre-wrap label:has(input:checked) {
  transform: scale(1.04) translateY(-4px) !important;
  box-shadow: 0 14px 36px rgba(28,23,17,0.28) !important;
  outline: none !important;
}
.genre-wrap label:has(input:checked)::after {
  content: '✓';
  position: absolute !important;
  top: 8px !important; right: 8px !important;
  width: 22px !important; height: 22px !important;
  background: #000 !important; color: #fff !important;
  border-radius: 50% !important;
  font-size: 13px !important; font-weight: 700 !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
  pointer-events: none !important;
  line-height: 1 !important; text-align: center !important;
  z-index: 10 !important;
}

/* ── Slider ── */
.gradio-slider { background: transparent !important; border: none !important; padding: 0 !important; }
.gradio-slider input[type=range] { accent-color: var(--accent) !important; }
.slider-info-box {
  background: var(--surface); border: 1.5px solid var(--border);
  border-radius: var(--radius); padding: 1rem 1.3rem 0.75rem; margin-bottom: 0.5rem;
}
.slider-info-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.15rem; }
.slider-pages { font-family: 'Playfair Display', serif; font-size: 1.45rem; color: var(--ink); }
.slider-tag {
  font-size: 0.65rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--accent); border: 1px solid var(--accent); padding: 0.18rem 0.6rem; border-radius: 999px;
}
.slider-foot { display: flex; justify-content: space-between; font-size: 0.7rem; color: #000; margin-top: 0.25rem; }

/* ── Find button ── */
.btn-row { display: flex !important; justify-content: center !important; margin: 2rem 0 1rem !important; }
.btn-find {
  background: var(--ink) !important; color: var(--surface) !important;
  border: 2px solid var(--ink) !important; border-radius: 999px !important;
  padding: 0.85rem 3rem !important; font-family: 'DM Sans', sans-serif !important;
  font-size: 1rem !important; font-weight: 500 !important;
  letter-spacing: 0.05em !important; cursor: pointer !important;
  transition: all 0.2s ease !important; min-width: 220px !important;
}
.btn-find:hover {
  background: var(--accent) !important; border-color: var(--accent) !important;
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 24px rgba(181,101,42,0.32) !important;
}

/* ── Results ── */
.results-header { margin: 2rem 0 1rem; border-top: 1px solid var(--border); padding-top: 1.5rem; }
.results-title { font-family: 'Playfair Display', serif; font-size: 1.9rem; font-weight: 400; color: var(--ink); margin-bottom: 0.2rem; }
.results-sub { color: #000; font-size: 0.83rem; }
.results-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
  gap: 1.4rem;
  padding-bottom: 3rem;
}
.no-results {
  text-align: center; padding: 3rem; color: #000;
  font-family: 'Playfair Display', serif; font-size: 1.25rem; font-style: italic;
}

/* ── Book card ── */
.book-card {
  background: var(--surface); border: 1.5px solid var(--border);
  border-radius: var(--radius); overflow: hidden;
  transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.book-card:hover { transform: translateY(-5px); box-shadow: 0 14px 36px rgba(28,23,17,0.11); }
.book-cover {
  position: relative; aspect-ratio: 5/7;
  display: flex; flex-direction: column; justify-content: space-between; padding: 0.9rem;
}
.cover-initials {
  width: 32px; height: 32px; border-radius: 50%;
  background: rgba(255,255,255,0.22); display: flex; align-items: center; justify-content: center;
  font-family: 'Playfair Display', serif; font-size: 0.82rem; color: #fff !important; backdrop-filter: blur(6px);
  position: relative; z-index: 2;
}
.cover-title {
  font-family: 'Playfair Display', serif; font-size: 0.88rem;
  color: #fff !important; line-height: 1.3; text-shadow: 0 1px 4px rgba(0,0,0,0.5);
  position: relative; z-index: 2;
}
.match-badge {
  position: absolute; top: 0.5rem; right: 0.5rem; z-index: 3;
  background: rgba(253,250,245,0.93); color: var(--ink);
  font-size: 0.58rem; font-weight: 600; letter-spacing: 0.07em;
  text-transform: uppercase; padding: 0.16rem 0.45rem; border-radius: 999px;
}
.book-meta { padding: 0.85rem; }
.book-title { font-family: 'Playfair Display', serif; font-size: 0.95rem; color: var(--ink); margin: 0 0 0.18rem; line-height: 1.3; }
.book-author { font-size: 0.7rem; color: #000; margin: 0 0 0.3rem; }
.book-stats { font-size: 0.7rem; color: #000; margin-bottom: 0.45rem; display: flex; gap: 0.3rem; align-items: center; }
.stars { color: var(--accent); letter-spacing: 1px; }
.rating-num { font-weight: 500; color: var(--ink); }
.sep { opacity: 0.35; }
.book-desc { font-size: 0.76rem; color: #111111; line-height: 1.55; margin: 0; }
"""

# ──────────────────────────────────────────────
# 7. TAB
# ──────────────────────────────────────────────
def build_discover_tab(liked_books_state=None, tabs=None):
    with gr.Tab("✦ Discover", id="discover"):

        # Trigger de scroll — se actualiza con un img onerror para forzar scroll al top
        scroll_trigger = gr.HTML("", visible=False)

        gr.HTML("""
        <div class="discover-header">
          <span class="eyebrow">Book Buddy · Marginalia</span>
          <h1>Find your next <em>read</em>.</h1>
          <p>Pick your mood, preferred length, and favourite genres — we'll do the rest.</p>
        </div>""")

        # 01 Mood
        gr.HTML("""<div class="section-label">
          <span class="section-number">01</span>
          <span class="section-title">What's your mood?</span>
        </div>""")
        with gr.Group(elem_classes=["mood-wrap"]):
            mood_cb = gr.CheckboxGroup(choices=MOOD_CHOICES, value=[], label="", show_label=False)

        gr.HTML('<hr class="section-divider">')

        # 02 Author
        gr.HTML("""<div class="section-label">
          <span class="section-number">02</span>
          <span class="section-title">Any favourite authors?</span>
        </div>""")
        with gr.Group(elem_classes=["author-wrap"]):
            author_cb = gr.CheckboxGroup(choices=AUTHORS, value=[], label="", show_label=False)

        gr.HTML('<hr class="section-divider">')

        # 03 Length
        gr.HTML("""<div class="section-label">
          <span class="section-number">03</span>
          <span class="section-title">How long?</span>
        </div>""")
        length_display = gr.HTML("""
        <div class="slider-info-box">
          <div class="slider-info-row">
            <span class="slider-pages">200 – 450 pages</span>
            <span class="slider-tag">Medium read</span>
          </div>
          <div class="slider-foot"><span>100 pages</span><span>700 pages</span></div>
        </div>""")
        with gr.Row():
            min_slider = gr.Slider(minimum=100, maximum=700, step=10, value=200, label="Min pages")
            max_slider = gr.Slider(minimum=100, maximum=700, step=10, value=450, label="Max pages")

        def update_length(lo, hi):
            lbl = label_for((lo + hi) / 2)
            return f"""
            <div class="slider-info-box">
              <div class="slider-info-row">
                <span class="slider-pages">{int(lo)} – {int(hi)} pages</span>
                <span class="slider-tag">{lbl}</span>
              </div>
              <div class="slider-foot"><span>100 pages</span><span>700 pages</span></div>
            </div>"""

        min_slider.change(update_length, [min_slider, max_slider], length_display)
        max_slider.change(update_length, [min_slider, max_slider], length_display)

        gr.HTML('<hr class="section-divider">')

        # 04 Genre
        gr.HTML("""<div class="section-label">
          <span class="section-number">04</span>
          <span class="section-title">Pick a genre (or several).</span>
        </div>""")
        with gr.Group(elem_classes=["genre-wrap"]):
            genre_cb = gr.CheckboxGroup(choices=GENRE_CHOICES, value=[], label="", show_label=False)

        with gr.Row(elem_classes=["btn-row"]):
            find_btn = gr.Button("✦  Find my books", elem_classes=["btn-find"])

        status_html = gr.HTML(value="")

        def find_and_navigate(moods_selected, authors_raw, genres_selected, min_pages, max_pages):
            ERR = "<p style='color:#B5652A;text-align:center;padding:1rem;font-size:0.95rem;'>"
            if not moods_selected:
                return ERR + "⚠️ Select at least one mood before searching.</p>", gr.update(), gr.update()
            if not genres_selected:
                return ERR + "⚠️ Select at least one genre before searching.</p>", gr.update(), gr.update()

            selected_moods   = [MOOD_KEY_MAP[m]  for m in moods_selected  if m in MOOD_KEY_MAP]
            selected_genres  = [GENRE_KEY_MAP[g] for g in genres_selected if g in GENRE_KEY_MAP]
            selected_authors = list(authors_raw or [])
            min_p, max_p     = int(min_pages), int(max_pages)

            top_books = get_discover_books(selected_moods, selected_genres, selected_authors, min_p, max_p)

            if not top_books:
                return (
                    ERR + "📚 No books matched your filters. Try broadening your selection.</p>",
                    gr.update(), gr.update(),
                )

            ok = (
                f"<p style='color:#5a9e72;text-align:center;padding:1rem;font-size:0.95rem;'>"
                f"✓ Found {len(top_books)} book{'s' if len(top_books)>1 else ''} — heading to your picks!</p>"
            )
            return ok, top_books, gr.update(selected="picks")

        # ── BACKEND-LESS FILTER + STATE WRITE ────────────────────────────────
        # find_and_navigate() scores books purely in Python (no model call).
        # On success it writes the top-10 results to liked_books_state, which
        # automatically triggers liked_books_state.change in app.py and renders
        # the Picks tab via get_final_ranking() (no _from_swipe flag set here).
        if liked_books_state is not None and tabs is not None:
            find_event = find_btn.click(
                fn=find_and_navigate,
                inputs=[mood_cb, author_cb, genre_cb, min_slider, max_slider],
                outputs=[status_html, liked_books_state, tabs],
            )
        else:
            find_btn.click(
                fn=lambda m, a, g, lo, hi: find_books(
                    ",".join(MOOD_KEY_MAP.get(x, x) for x in m),
                    a, ",".join(GENRE_KEY_MAP.get(x, x) for x in g), lo, hi
                ),
                inputs=[mood_cb, author_cb, genre_cb, min_slider, max_slider],
                outputs=status_html,
            )
            find_event = None

        return find_event, scroll_trigger, mood_cb, author_cb, genre_cb, min_slider, max_slider, status_html


# ──────────────────────────────────────────────
# 8. STANDALONE
# ──────────────────────────────────────────────
if __name__ == "__main__":
    with gr.Blocks(title="Book Buddy — Discover") as demo:
        with gr.Tabs():
            build_discover_tab()
    demo.launch(css=CUSTOM_CSS)