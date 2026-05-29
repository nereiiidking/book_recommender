"""
app.py
------
Punto de entrada de la app Book Buddy Finder.
"""

import gradio as gr
from discover_tab import build_discover_tab, CUSTOM_CSS as DISCOVER_CSS
from quiz_tab import build_quiz_tab
from swipe_tab import build_swipe_tab
from recommendations_tab import build_recommendations_tab, build_picks_html

# ─── SHARED STATE ─────────────────────────────────────────────────────────────
# These two gr.State objects are the data bus between all tabs:
#   quiz_answers_state  → filled by Quiz; read by Swipe (to query the model)
#                         and by Picks (to re-rank / find new books)
#   liked_books_state   → written by Swipe (all 10 swipe books, flagged _from_swipe=True)
#                         OR by Discover (top filtered books, no flag).
#                         Its .change event automatically triggers build_picks_html.
# ──────────────────────────────────────────────────────────────────────────────


CUSTOM_CSS = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
    font-family: 'Work Sans', -apple-system, sans-serif !important;
}
h1, h2, h3 { font-family: 'Instrument Serif', Georgia, serif !important; }
.gr-button-primary {
    background: #2b2b2b !important;
    color: #faf6f0 !important;
    border-radius: 9999px !important;
}

/* ── Tipografía global en negro ── */
:root {
    --body-text-color: #000000;
    --body-text-color-subdued: #000000;
    --label-text-color: #000000;
    --input-text-color: #000000;
    --block-title-text-color: #000000;
}
.gradio-container * {
    color: #000000 !important;
}
/* Excepciones: texto blanco sobre fondos oscuros/coloridos — se definen
   en DISCOVER_CSS con !important y mayor especificidad, así que ganan */
"""


def build_app():
    with gr.Blocks(
        title="Book Buddy Finder",
        theme=gr.themes.Soft(
            primary_hue="orange",
            neutral_hue="gray",
        ),
        css=CUSTOM_CSS + "\n" + DISCOVER_CSS,
    ) as demo:

        gr.Markdown(
            """
            <div style="text-align:center; padding: 32px 16px 16px 16px;">
                <p style="font-size: 12px; letter-spacing: 4px; color: #000; text-transform: uppercase;">
                    📖 Marginalia — A Book Recommender
                </p>
                <h1 style="font-family: serif; font-size: 56px; margin: 16px 0 8px 0; line-height: 1.1; color: #000;">
                    Find the book <em>you didn't know</em><br>you were looking for.
                </h1>
                <p style="font-size: 17px; color: #000; max-width: 600px; margin: 0 auto;">
                    Tell us your mood, favorite authors, ideal length and genre. We'll find the rest.
                </p>
            </div>
            """
        )

        quiz_answers_state = gr.State([])   # list[str] — one answer per quiz question
        liked_books_state  = gr.State([])   # list[dict] — swipe books (flagged) or discover results

        with gr.Tabs() as tabs:
            # Discover tab: filters books locally and writes top matches to liked_books_state
            _, discover_scroll, disc_mood, disc_author, disc_genre, disc_min, disc_max, disc_status = build_discover_tab(liked_books_state, tabs)

            with gr.Tab("Quiz", id="quiz"):
                # Quiz tab: collects answers and stores them in quiz_answers_state
                quiz_start_screen, quiz_question_screen, quiz_current_q = build_quiz_tab(
                    quiz_answers_state, tabs
                )

            with gr.Tab("Swipe", id="swipe"):
                # Swipe tab: reads quiz_answers_state to fetch 10 books from backend;
                # on completion writes all 10 (flagged _from_swipe=True) to liked_books_state
                swipe_loading_screen, swipe_swipe_screen, _, _ = build_swipe_tab(
                    quiz_answers_state, liked_books_state, tabs
                )

            with gr.Tab("Picks", id="picks"):
                # Picks tab: rendered reactively — it does NOT fetch data itself;
                # it waits for liked_books_state.change (wired below)
                picks_empty, picks_results, picks_html = build_recommendations_tab(
                    quiz_answers_state, liked_books_state, tabs,
                    quiz_start_screen, quiz_question_screen, quiz_current_q,
                    swipe_loading_screen, swipe_swipe_screen,
                    discover_scroll,
                    disc_mood, disc_author, disc_genre, disc_min, disc_max, disc_status,
                )

        # ── CENTRAL REACTIVE TRIGGER ──────────────────────────────────────────
        # Any tab that wants to populate Picks just writes to liked_books_state.
        # This single .change listener calls build_picks_html, which inspects
        # the _from_swipe flag to decide which backend function to call:
        #   • _from_swipe=True  → get_picks_from_swipe()  (generates 10 NEW books)
        #   • no flag           → get_final_ranking()      (ranks discover results)
        # show_progress=False prevents a stale spinner appearing on the Picks tab.
        liked_books_state.change(
            fn=build_picks_html,
            inputs=[quiz_answers_state, liked_books_state],
            outputs=[picks_empty, picks_results, picks_html],
            show_progress=False,
        )

        gr.Markdown(
            """
            <hr style="margin-top: 40px; border: none; border-top: 1px solid #eee;">
            <div style="text-align:center; padding: 20px; color: #000; font-size: 12px;">
                📖 Marginalia · Made for slow readers and quiet evenings.
            </div>
            """
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
