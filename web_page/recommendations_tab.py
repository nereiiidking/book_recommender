"""
recommendations_tab.py — Tab "Picks"
Muestra todos los libros recomendados de una vez.
Se carga automáticamente cuando liked_books_state cambia.
"""

import gradio as gr
from backend_mock import get_final_ranking, get_picks_from_swipe


def _card(book, rank):
    color  = book.get("color", "#c9a96e")
    thumb  = book.get("thumbnail", "") or ""
    has_thumb = thumb and thumb not in ("nan", "None")
    year   = book.get("year", "")
    year_str = f" · {year}" if year else ""

    if has_thumb:
        cover_html = (
            f'<img src="{thumb}" loading="lazy" '
            f'style="width:80px;height:112px;object-fit:cover;border-radius:8px;'
            f'box-shadow:0 6px 16px rgba(0,0,0,0.18);display:block;" '
            f"onerror=\"this.outerHTML='<div style=&quot;width:80px;height:112px;"
            f"background:{color};border-radius:8px;"
            f"box-shadow:0 6px 16px rgba(0,0,0,0.18);&quot;></div>'\">"
        )
    else:
        cover_html = (
            f'<div style="width:80px;height:112px;background:{color};'
            f'border-radius:8px;box-shadow:0 6px 16px rgba(0,0,0,0.18);"></div>'
        )

    return f"""
    <div style="display:flex; gap:24px; border:1px solid #e5e5e5; background:#fafafa;
                border-radius:24px; padding:28px; box-shadow:0 4px 12px rgba(0,0,0,0.04);
                margin-bottom:16px;">
        <div style="display:flex; flex-direction:column; align-items:center; gap:12px; min-width:88px;">
            <span style="font-family:serif; font-size:48px; line-height:1; color:#000000;">
                {str(rank).zfill(2)}
            </span>
            {cover_html}
        </div>
        <div style="flex:1;">
            <h3 style="font-family:serif; font-size:26px; margin:0 0 6px 0; line-height:1.2;">
                {book['title']}
            </h3>
            <p style="font-style:italic; color:#333; margin:0 0 16px 0; font-size:14px;">
                by {book['author']}{year_str}
            </p>
            <p style="font-size:14px; line-height:1.6; color:#111; margin:0 0 18px 0;">
                {book.get('description', '')}
            </p>
            <div style="background:#f0eae0; border-radius:16px; padding:16px 20px;">
                <span style="font-size:10px; letter-spacing:3px; color:#111; text-transform:uppercase;">
                    Why this one
                </span>
                <p style="font-family:serif; font-size:16px; line-height:1.5; color:#000000; margin:8px 0 0 0;">
                    {book.get('reason', 'A solid pick based on your taste.')}
                </p>
            </div>
        </div>
    </div>
    """


def _render_all(ranked):
    if not ranked:
        return ""
    return "".join(_card(b, i + 1) for i, b in enumerate(ranked))


_SCROLL_TOP = '<img src=".invalid" onerror="this.style.display=\'none\';window.scrollTo(0,0);" style="display:none">'


def build_picks_html(quiz_answers, books):
    """
    Public entry point — wired to liked_books_state.change in app.py.
    Decides which backend function to call based on the _from_swipe flag:
      • Swipe flow  → get_picks_from_swipe()  : generates 10 NEW books not seen in swipe
      • Discover flow → get_final_ranking()   : re-ranks the discover results by relevance
    Returns three gr.update values for (empty_screen, results_screen, html_content).
    """
    if not books:
        return gr.update(visible=True), gr.update(visible=False), ""
    if books and books[0].get("_from_swipe"):
        # Strip the internal flag before passing to the backend
        swipe_books = [{k: v for k, v in b.items() if k != "_from_swipe"} for b in books]
        ranked = get_picks_from_swipe(quiz_answers or [], swipe_books)
    else:
        ranked = get_final_ranking(quiz_answers or [], books)
    all_str = _render_all(ranked)
    return gr.update(visible=False), gr.update(visible=True), _SCROLL_TOP + all_str


def build_recommendations_tab(
    quiz_answers_state, liked_books_state, tabs,
    quiz_start_screen, quiz_question_screen, quiz_current_q,
    swipe_loading_screen, swipe_swipe_screen,
    discover_scroll_trigger=None,
    disc_mood=None, disc_author=None, disc_genre=None,
    disc_min=None, disc_max=None, disc_status=None,
):

    with gr.Column():

        # --- Pantalla de espera ---
        with gr.Column(visible=True) as empty_screen:
            gr.Markdown(
                """
                <div style="text-align:center; padding: 60px 20px;">
                    <p style="font-size: 12px; letter-spacing: 4px; color: #111; text-transform: uppercase;">
                        ✨ Locked
                    </p>
                    <h2 style="font-family: serif; font-size: 44px; margin: 16px 0;">
                        Finish the surveys first.
                    </h2>
                    <p style="color: #111; max-width: 420px; margin: 0 auto;">
                        Take the quiz, swipe through your stack, or use the Discover filters —
                        your final ranked list will appear here.
                    </p>
                </div>
                """
            )

        # --- Resultados ---
        with gr.Column(visible=False) as results_screen:
            gr.Markdown(
                """
                <div style="text-align:center; margin-bottom: 40px;">
                    <p style="font-size: 11px; letter-spacing: 4px; color: #111; text-transform: uppercase;">
                        🏆 Your picks
                    </p>
                    <h2 style="font-family: serif; font-size: 52px; margin: 16px 0 8px 0;">
                        Your <em style="color:#d97757;">top reads</em>.
                    </h2>
                </div>
                """
            )
            all_books_html = gr.HTML("")
            gr.Markdown("<hr style='margin:32px 0; border:none; border-top:1px solid #eee;'>")
            start_over_btn = gr.Button("↻ Start over", variant="primary")

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    # Start over: resetea quiz, swipe y picks sin tocar liked_books_state
    # (tocarlo dispararía liked_books_state.change simultáneamente con este reset,
    # dos eventos compitiendo por los mismos outputs = cuelgue)
    _scroll = '<img src=".invalid" onerror="this.style.display=\'none\';window.scrollTo(0,0);" style="display:none">'

    def reset():
        base = [
            gr.update(visible=True),             # empty_screen
            gr.update(visible=False),            # results_screen
            "",                                  # all_books_html
            gr.update(selected="discover"),      # tabs
            [],                                  # quiz_answers_state
            0,                                   # quiz_current_q
            gr.update(visible=True),             # quiz_start_screen
            gr.update(visible=False),            # quiz_question_screen
            gr.update(visible=True),             # swipe_loading_screen
            gr.update(visible=False),            # swipe_swipe_screen
        ]
        if discover_scroll_trigger is not None:
            base.append(gr.update(value=_scroll, visible=True))
        if disc_mood is not None:
            base += [
                gr.update(value=[]),             # mood_cb
                gr.update(value=[]),             # author_cb
                gr.update(value=[]),             # genre_cb
                gr.update(value=200),            # min_slider
                gr.update(value=450),            # max_slider
                gr.update(value=""),             # status_html
            ]
        return tuple(base)

    _outputs = [
        empty_screen, results_screen, all_books_html,
        tabs,
        quiz_answers_state, quiz_current_q,
        quiz_start_screen, quiz_question_screen,
        swipe_loading_screen, swipe_swipe_screen,
    ]
    if discover_scroll_trigger is not None:
        _outputs.append(discover_scroll_trigger)
    if disc_mood is not None:
        _outputs += [disc_mood, disc_author, disc_genre, disc_min, disc_max, disc_status]

    start_over_btn.click(fn=reset, outputs=_outputs, show_progress="hidden")

    return empty_screen, results_screen, all_books_html
