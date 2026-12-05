"""panneau.py : un panneau Gradio pour essayer le RAG à la main (bonus). Ce n'est pas du RAG.

poser(question, options) -> (reponse, chunks)   ; options = dict {nom_option: True/False}
"""
from rag_outils import formater

_ouvert = None


def lancer_panneau(poser, options):
    import gradio as gr
    global _ouvert
    if _ouvert is not None:
        try:
            _ouvert.close()
        except Exception:
            pass

    def go(question, cochees, hist):
        if not question.strip():
            return "Posez une question.", "", hist
        try:
            reponse, chunks = poser(question, {o: o in cochees for o in options}, hist)
        except Exception as e:
            return f"Erreur : {e}", "", hist
        hist = hist + [{"role": "user", "content": question},
                       {"role": "assistant", "content": reponse}]
        return reponse, formater(chunks), hist

    with gr.Blocks() as app:  
        question = gr.Textbox(label="Question")
        cases = gr.CheckboxGroup(list(options), value=[o for o, v in options.items() if v], label="Options")
        bouton = gr.Button("Demander")
        reponse = gr.Textbox(label="Réponse", lines=6)
        passages = gr.Textbox(label="Passages utilisés", lines=10)
        hist = gr.State([])
        bouton.click(go, [question, cases, hist], [reponse, passages, hist])
        question.submit(go, [question, cases, hist], [reponse, passages, hist])
    app.launch(inline=True, prevent_thread_lock=True)
    _ouvert = app
    return app