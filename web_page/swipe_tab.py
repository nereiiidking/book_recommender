"""
swipe_tab.py
"""

import gradio as gr
from backend_mock import get_swipe_books


def render_book_card(book):
    if not book:
        return ""
    thumb     = book.get("thumbnail", "") or ""
    has_thumb = thumb and thumb not in ("nan", "None")
    c         = book.get("color", "#7AB8C9")
    year      = book.get("year", "")
    year_str  = f" · {year}" if year else ""
    reason    = book.get("reason", "A personalised pick based on your quiz answers.")

    img_tag = (
        f'<img src="{thumb}" loading="lazy" '
        f'style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;" '
        f"onerror=\"this.style.display='none'\">"
    ) if has_thumb else ""

    return f"""
    <div style="
        display: flex;
        border-radius: 24px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0,0,0,0.18);
        background: #fafafa;
        min-height: 420px;
        border: 1px solid #e5e5e5;
    ">
        <div style="position:relative; width:200px; flex-shrink:0; background:{c};">
            {img_tag}
        </div>
        <div style="
            flex: 1;
            padding: 32px;
            display: flex;
            flex-direction: column;
            gap: 14px;
            overflow-y: auto;
        ">
            <p style="font-size:11px; letter-spacing:3px; color:#888; text-transform:uppercase; margin:0;">
                📖 Suggested for you
            </p>
            <div>
                <h2 style="font-family:serif; font-size:26px; margin:0 0 6px 0; line-height:1.2; color:#111;">
                    {book['title']}
                </h2>
                <p style="font-style:italic; color:#555; margin:0; font-size:14px;">
                    by {book['author']}{year_str}
                </p>
            </div>
            <p style="font-size:14px; line-height:1.6; color:#333; margin:0; flex:1;">
                {book['description']}
            </p>
            <div style="background:#f0eae0; border-radius:16px; padding:16px 20px; flex-shrink:0;">
                <span style="font-size:10px; letter-spacing:3px; color:#111; text-transform:uppercase;">
                    Why this one
                </span>
                <p style="font-family:serif; font-size:15px; line-height:1.5; color:#000; margin:8px 0 0 0;">
                    {reason}
                </p>
            </div>
        </div>
    </div>
    """


def build_swipe_tab(quiz_answers_state, liked_books_state, tabs):
    books_state  = gr.State([])
    index_state  = gr.State(0)
    liked_state  = gr.State([])
    passed_state = gr.State([])

    with gr.Column():

        # --- Pantalla de carga ---
        with gr.Column(visible=True) as loading_screen:
            gr.Markdown(
                """
                <div style="text-align:center; padding: 60px 20px;">
                    <p style="font-size: 12px; letter-spacing: 4px; color: #111; text-transform: uppercase;">
                        📖 Swipe
                    </p>
                    <h2 style="font-family: serif; font-size: 36px; margin: 16px 0;">
                        Ready to discover your stack?
                    </h2>
                    <p style="color: #111; max-width: 400px; margin: 0 auto;">
                        Complete the Quiz tab first, then hit the button below to get 10 personalised books to swipe through.
                    </p>
                </div>
                """
            )
            load_error_md = gr.Markdown("", visible=False)
            load_btn = gr.Button("Deal my stack 📚", variant="primary", size="lg")

        # --- Pantalla de swipe ---
        with gr.Column(visible=False) as swipe_screen:
            progress_md = gr.Markdown("")
            card_html   = gr.HTML("")
            with gr.Row():
                pass_btn = gr.Button("❌  Pass", size="lg")
                keep_btn = gr.Button("❤️  Keep", variant="primary", size="lg")
            gr.Markdown(
                "<p style='text-align:center; color:#333; font-size:12px;'>"
                "Right to keep, left to pass.</p>"
            )

    # ------------------------------------------------------------------
    # Helpers / Handlers
    # ------------------------------------------------------------------

    def _progress(card, total, n_liked):
        return (f"<p style='text-align:center; color:#111; font-size:12px; "
                f"letter-spacing:3px;'>CARD {card} / {total}  ·  ♥ {n_liked}</p>")

    # ── BACKEND CALL 1: fetch personalised swipe deck ─────────────────────────
    # Triggered when the user clicks "Deal my stack".
    # Reads quiz_answers_state and calls get_swipe_books() in backend_mock.
    # On success, hides the loading screen and shows the first card.
    def load_stack(quiz_answers):
        if not quiz_answers or len(quiz_answers) < 5:
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                [], 0, [], [],
                "", "",
                gr.update(
                    value="⚠️ Complete the Quiz tab first — we need your answers to build your stack.",
                    visible=True,
                ),
            )
        try:
            books = get_swipe_books(quiz_answers or [])
        except Exception as e:
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                [], 0, [], [],
                "", "",
                gr.update(value=f"⚠️ Error: {e}", visible=True),
            )
        if not books:
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                [], 0, [], [],
                "", "",
                gr.update(visible=False),
            )
        first    = books[0]
        progress = _progress(1, len(books), 0)
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            books, 0, [], [],
            progress, render_book_card(first),
            gr.update(visible=False),
        )

    load_btn.click(
        fn=load_stack,
        inputs=[quiz_answers_state],
        outputs=[loading_screen, swipe_screen,
                 books_state, index_state, liked_state, passed_state,
                 progress_md, card_html, load_error_md],
    )

    # ── SWIPE DECISION HANDLER ────────────────────────────────────────────────
    # Called on every Keep / Pass button click.
    # Advances the card index. When the last card is swiped, writes all 10
    # books to liked_books_state with _from_swipe=True so that recommendations_tab
    # knows to call get_picks_from_swipe() instead of get_final_ranking().
    def make_decide(direction):
        def handler(books, idx, liked, passed):
            if not books or idx >= len(books):
                return (
                    gr.update(visible=False),
                    books, idx, liked, passed,
                    "", "",
                    [{**b, "_from_swipe": True} for b in books],  # todos los swipe como contexto
                    gr.update(selected="picks"),
                )
            current = books[idx]
            if direction == "keep":
                liked = liked + [current]
            else:
                passed = passed + [current]
            new_idx = idx + 1

            if new_idx >= len(books):
                # Fin del swipe → picks recibe todos como contexto para generar nuevos
                return (
                    gr.update(visible=False),
                    books, new_idx, liked, passed,
                    "", "",
                    [{**b, "_from_swipe": True} for b in books],
                    gr.update(selected="picks"),
                )

            next_book = books[new_idx]
            progress  = _progress(new_idx + 1, len(books), len(liked))
            return (
                gr.update(visible=True),
                books, new_idx, liked, passed,
                progress, render_book_card(next_book),
                gr.update(),   # liked_books_state sin cambio
                gr.update(),   # tabs sin cambio
            )
        return handler

    _swipe_outputs = [
        swipe_screen,
        books_state, index_state, liked_state, passed_state,
        progress_md, card_html,
        liked_books_state, tabs,
    ]

    keep_event = keep_btn.click(
        fn=make_decide("keep"),
        inputs=[books_state, index_state, liked_state, passed_state],
        outputs=_swipe_outputs,
    )
    pass_event = pass_btn.click(
        fn=make_decide("pass"),
        inputs=[books_state, index_state, liked_state, passed_state],
        outputs=_swipe_outputs,
    )

    return loading_screen, swipe_screen, keep_event, pass_event
