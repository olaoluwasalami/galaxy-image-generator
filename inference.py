"""Inference for the original TensorFlow galaxy generator SavedModel."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import secrets

import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_DIR = Path(__file__).resolve().parent / "galaxy_generator"
LATENT_SIZE = 100
IMAGE_SIZE = 256
INPUT_KEY = "dense_6_input"
OUTPUT_KEY = "conv2d_transpose_15"
MAX_IMAGES = 4
MAX_SEED = 2**32 - 1


@lru_cache(maxsize=1)
def load_generator():
    """Load the exported graph, not a rebuilt Keras architecture."""
    model = tf.saved_model.load(str(MODEL_DIR))
    function = model.signatures["serving_default"]
    expected_input = tf.TensorShape([None, LATENT_SIZE])
    expected_output = tf.TensorShape([None, IMAGE_SIZE, IMAGE_SIZE, 3])
    inp = function.structured_input_signature[1][INPUT_KEY]
    out = function.structured_outputs[OUTPUT_KEY]
    if inp.shape != expected_input or inp.dtype != tf.float32:
        raise RuntimeError(f"Unexpected model input: {inp}")
    if out.shape != expected_output or out.dtype != tf.float32:
        raise RuntimeError(f"Unexpected model output: {out}")
    return function


def resolve_seed(seed: int | None = None) -> int:
    if seed is None:
        return secrets.randbelow(MAX_SEED + 1)
    if int(seed) != seed or not 0 <= int(seed) <= MAX_SEED:
        raise ValueError(f"Seed must be a whole number between 0 and {MAX_SEED}.")
    return int(seed)


def generate_galaxies(count: int = 1, seed: int | None = None):
    """Generate PIL images and return the exact seed used.

    The SavedModel was exported with a tanh output, so [-1, 1] maps to [0, 255].
    No input galaxy or training dataset is required for inference.
    """
    if int(count) != count or not 1 <= int(count) <= MAX_IMAGES:
        raise ValueError(f"Count must be a whole number between 1 and {MAX_IMAGES}.")
    count = int(count)
    seed = resolve_seed(seed)
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((count, LATENT_SIZE), dtype=np.float32)
    images = load_generator()(**{INPUT_KEY: tf.convert_to_tensor(latent)})[OUTPUT_KEY].numpy()
    if images.shape != (count, IMAGE_SIZE, IMAGE_SIZE, 3):
        raise RuntimeError(f"Unexpected output shape: {images.shape}")
    if not np.isfinite(images).all():
        raise RuntimeError("Model produced non-finite pixel values.")
    pixels = np.rint(np.clip((images + 1.0) / 2.0, 0, 1) * 255).astype(np.uint8)
    return [Image.fromarray(image) for image in pixels], seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("generated"))
    args = parser.parse_args()
    images, seed = generate_galaxies(args.count, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, image in enumerate(images, 1):
        path = args.output_dir / f"galaxy-{seed}-{idx:02d}.png"
        image.save(path)
        print(path)
    print(f"Seed: {seed}")


if __name__ == "__main__":
    main()
