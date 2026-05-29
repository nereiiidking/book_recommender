"""
quiz_tab.py
"""

import gradio as gr
from backend_mock import get_quiz_questions


def build_quiz_tab(quiz_answers_state, tabs):
    # Fetch question definitions from the backend once at build time (static list).
    # The answers collected here are stored in quiz_answers_state and later read
    # by swipe_tab (to query the model) and recommendations_tab (to re-rank results).
    questions = get_quiz_questions()
    total = len(questions)

    current_q = gr.State(0)

    with gr.Column() as quiz_container:

        # --- Pantalla de inicio ---
        with gr.Column(visible=True) as start_screen:
            gr.Markdown(
                """
                <div style="text-align:center; padding: 40px 20px;">
                    <p style="font-size: 12px; letter-spacing: 4px; color: #111; text-transform: uppercase;">
                        ✨ Guided quiz
                    </p>
                    <h1 style="font-family: serif; font-size: 48px; margin: 16px 0;">
                        A quiet little <em>quiz</em>.
                    </h1>
                    <p style="font-size: 18px; color: #111; max-width: 500px; margin: 0 auto;">
                        A few short questions. Pick an option — or write your own.
                    </p>
                </div>
                """
            )
            start_btn = gr.Button("✨ Begin the quiz", variant="primary", size="lg")

        # --- Pantalla de pregunta ---
        with gr.Column(visible=False) as question_screen:
            counter_md   = gr.Markdown(f"01 / {str(total).zfill(2)}")
            question_md  = gr.Markdown(questions[0]["question"])
            radio        = gr.Radio(choices=questions[0]["options"], label="Pick one", interactive=True)
            custom_input = gr.Textbox(
                label="…or write your own answer",
                placeholder="Your own words",
                lines=1,
            )
            # finish_btn empieza oculto; start_btn.click lo muestra brevemente
            # para que Gradio lo monte en el DOM, y luego lo oculta.
            # Así gr.update(visible=True) funciona cuando llega la última pregunta.
            next_btn   = gr.Button("Next →", variant="primary", visible=True)
            finish_btn = gr.Button("Next →", variant="primary", visible=False)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def start_quiz():
        q = questions[0]
        return (
            gr.update(visible=False),                    # start_screen
            gr.update(visible=True),                     # question_screen
            gr.update(value=f"01 / {str(total).zfill(2)}"),  # counter_md
            gr.update(value=q["question"]),              # question_md
            gr.update(choices=q["options"], value=None), # radio
            gr.update(value=""),                         # custom_input
            gr.update(visible=True),                     # next_btn visible
            gr.update(visible=True),                     # finish_btn visible momentáneamente (fuerza montaje DOM)
            0,                                           # current_q
        )

    def hide_finish():
        # Se llama inmediatamente después de start_quiz para ocultar finish_btn
        return gr.update(visible=False)

    start_btn.click(
        fn=start_quiz,
        outputs=[
            start_screen, question_screen,
            counter_md, question_md, radio, custom_input,
            next_btn, finish_btn, current_q,
        ],
    ).then(
        fn=hide_finish,
        outputs=[finish_btn],
    )

    # --- Next (preguntas intermedias) ---
    def handle_next(radio_val, custom_val, answers, idx):
        answer = (custom_val or "").strip() or radio_val or ""
        answers = list(answers or [])
        while len(answers) <= idx:
            answers.append(None)
        answers[idx] = answer

        next_idx      = idx + 1
        q             = questions[next_idx]
        going_to_last = (next_idx == total - 1)

        return (
            answers,
            next_idx,
            gr.update(value=f"{str(next_idx + 1).zfill(2)} / {str(total).zfill(2)}"),
            gr.update(value=q["question"]),
            gr.update(choices=q["options"], value=None),
            gr.update(value=""),
            gr.update(visible=not going_to_last),   # next_btn
            gr.update(visible=going_to_last),        # finish_btn
        )

    next_btn.click(
        fn=handle_next,
        inputs=[radio, custom_input, quiz_answers_state, current_q],
        outputs=[
            quiz_answers_state, current_q,
            counter_md, question_md, radio, custom_input,
            next_btn, finish_btn,
        ],
    )

    # --- Finish (última pregunta) → guarda y salta a Swipe ---
    def handle_finish(radio_val, custom_val, answers, idx):
        answer = (custom_val or "").strip() or radio_val or ""
        answers = list(answers or [])
        while len(answers) <= idx:
            answers.append(None)
        answers[idx] = answer
        return answers

    # On the last question: save the final answer to quiz_answers_state,
    # then navigate to the Swipe tab. swipe_tab will read quiz_answers_state
    # when the user clicks "Deal my stack" to fetch personalised books.
    finish_btn.click(
        fn=handle_finish,
        inputs=[radio, custom_input, quiz_answers_state, current_q],
        outputs=[quiz_answers_state],
    ).then(
        fn=lambda: gr.update(selected="swipe"),
        outputs=[tabs],
    )

    return start_screen, question_screen, current_q
