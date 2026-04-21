import gradio as gr
import pandas as pd
from src.evolver import TokenizerEvolver
from src.corpus import load_corpus

def run_demo(gens, pop):
    corpus = load_corpus()
    evolver = TokenizerEvolver()
    best = evolver.evolve(corpus, gens, pop)
    # Load DB for plots
    df = pd.read_sql("SELECT * FROM generations", evolver.conn)
    return df, best  # return plot data + path

with gr.Blocks(title="Meta-Token Optimizer — Live 2026 Demo") as demo:
    gr.Markdown("# Meta-Token Optimizer\nSelf-improving tokenization for autonomous science")
    gens = gr.Slider(4, 20, value=8, label="Generations")
    pop = gr.Slider(4, 16, value=8, label="Population")
    btn = gr.Button("Evolve Tokenizers")
    plot = gr.DataFrame()
    best_out = gr.Textbox()
    btn.click(run_demo, [gens, pop], [plot, best_out])

demo.launch()