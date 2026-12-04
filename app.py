import json
import gradio as gr
from rag import RAG

rag = RAG("docs")

def ask(question):
    if not question.strip():
        return "Please enter a question.", ""
    answer, hits = rag.answer(question)
    sources = "\n\n".join(
        f"[{i+1}] {src} (score {s:.2f})\n{txt[:300]}..." for i, (txt, src, s) in enumerate(hits)
    )
    return answer, sources

demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(label="Ask a question about your documents"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Retrieved sources")],
    title="Document Q&A (RAG)",
)
demo.launch(share=True, debug=True)
