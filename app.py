"""Gradio interface for GalaxyGAN."""
from pathlib import Path
import os

# Use modest thread counts on small CPU hosts. Set these before importing TensorFlow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import gradio as gr
from inference import generate_galaxies, load_generator, MAX_IMAGES, MAX_SEED

EXAMPLES = Path(__file__).resolve().parent / "examples"
CSS = """
.gradio-container {max-width: 1120px !important; margin: auto !important;}
#hero {border-bottom: 1px solid var(--border-color-primary); padding: 24px 0 16px;}
#hero h1 {font-size: clamp(2rem, 5vw, 3.2rem); letter-spacing: -.055em; margin-bottom: 0;}
#hero p {max-width: 670px; color: var(--body-text-color-subdued);}
#controls {min-width: 240px; padding: 12px;}
#gallery .grid-wrap {min-height: 320px;}
"""

def run(count, seed):
    try:
        images, used_seed = generate_galaxies(count, seed)
    except (TypeError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    gallery = [(image, f"Galaxy {i}") for i, image in enumerate(images, 1)]
    return gallery, f"**Seed used:** `{used_seed}` · **Resolution:** 256 × 256 RGB"


def build_app():
    # Load once at startup so deployment errors are explicit.
    load_generator()
    examples = [(str(path), f"Example {i}") for i, path in
                enumerate(sorted(EXAMPLES.glob("galaxy-*.png")), 1)][:4]
    theme = gr.themes.Soft(primary_hue="violet", neutral_hue="slate")
    with gr.Blocks(title="GalaxyGAN · Synthetic Galaxy Generator", theme=theme, css=CSS) as demo:
        gr.Markdown(
            "# GalaxyGAN\nGenerate synthetic galaxy imagery with a trained TensorFlow GAN.",
            elem_id="hero",
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=240, elem_id="controls"):
                gr.Markdown("### Generate")
                count = gr.Slider(1, MAX_IMAGES, value=1, step=1, label="Number of galaxies")
                seed = gr.Number(value=None, precision=0, minimum=0, maximum=MAX_SEED,
                                 label="Random seed (optional)",
                                 info="Leave blank for a new random seed.")
                button = gr.Button("Generate galaxies", variant="primary")
                gr.Markdown("Each image is generated from a random 100-dimensional latent vector. No image upload is needed.")
            with gr.Column(scale=3):
                gallery = gr.Gallery(value=examples, label="Galaxy images", columns=2, rows=2,
                                     object_fit="contain", height="auto", elem_id="gallery",
                                     show_download_button=True, format="png")
                status = gr.Markdown("Examples from the original saved generator." if examples else "Select Generate galaxies to start.")
        with gr.Accordion("About the model", open=False):
            gr.Markdown(
                "The model is an original 2022 TensorFlow/Keras SavedModel. "
                "It generates 256 × 256 RGB images with a tanh output from sampled latent vectors. "
                "These are synthetic images, not telescope observations; they are not validated for scientific analysis."
            )
        button.click(run, inputs=[count, seed], outputs=[gallery, status],
                     api_name="generate", concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build_app().queue(max_size=8, default_concurrency_limit=1).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860"))),
    )
