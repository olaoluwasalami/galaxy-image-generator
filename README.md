---
title: GalaxyGAN
emoji: 🌌
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
suggested_hardware: cpu-basic
---

# GalaxyGAN

Generate synthetic 256 × 256 RGB galaxy images using an original TensorFlow/Keras GAN generator saved in July 2022. The project packages the original SavedModel with a Gradio demo, reproducible inference, test coverage and optional CI/CD.

## Generated examples

The following images were produced from the **actual bundled trained weights**, with a standard-normal latent vector and seed 42; they are unedited.

| Galaxy 1 | Galaxy 2 | Galaxy 3 | Galaxy 4 |
|---|---|---|---|
| ![Generated galaxy 1](examples/galaxy-42-01.png) | ![Generated galaxy 2](examples/galaxy-42-02.png) | ![Generated galaxy 3](examples/galaxy-42-03.png) | ![Generated galaxy 4](examples/galaxy-42-04.png) |

These images are synthetic, not astronomical observations. Some noise, checkerboard and colour artefacts are visible. The original training distribution and dataset provenance have not been verified. This model is a demonstration, not a scientifically validated simulation or image-to-image generator.

## Model specification

| Field | Value |
|---|---|
| Original TensorFlow version | 2.6.4 |
| SavedModel signature | `serving_default` |
| Input tensor | `dense_6_input`, float32, shape (batch, 100) |
| Output tensor | `conv2d_transpose_15`, float32, shape (batch, 256, 256, 3) |
| Final activation | tanh |
| Model file size | Approx. 32 MiB uncompressed |
| Inference | TensorFlow 2.17.1 CPU, no retraining required |

The service samples standard-normal latent vectors (an inference assumption) and uses the original exported graph. The raw tanh output is mapped linearly from [-1, 1] to [0, 255] without enhancement. No training images or discriminator are required.

## Repository structure

```text
GalaxyGAN/
├── app.py                    # Gradio interface and /generate endpoint
├── inference.py              # SavedModel loading and inference CLI
├── galaxy_generator/
│   ├── saved_model.pb
│   ├── keras_metadata.pb
│   ├── assets/               # Original empty directory
│   └── variables/
│       ├── variables.data-00000-of-00001
│       └── variables.index
├── examples/                 # Real inference samples
├── tests/test_inference.py
├── requirements.txt
├── Dockerfile
├── MODEL_SHA256SUMS.txt
└── .github/workflows/         # CI and opt-in deployment
```

## 1. Run locally

On Linux x86-64 with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://localhost:7860. Choose the number of outputs and optionally set a seed. Leaving seed blank produces a new seed, shown with the images. A repeated seed and count reproduce the same results on the tested runtime; other hardware or TensorFlow versions may introduce small numerical differences.

If the TensorFlow CPU wheel is not available for your operating system or processor, use the Docker option below (on ARM hardware the image may require an x86-64 emulation platform).

You can also generate images without the UI:

```bash
python inference.py --count 4 --seed 42 --output-dir generated
```

Test inference:

```bash
python -m unittest discover -s tests -v
```

## 2. Publish the source on GitHub

First review whether you have permission to publish the model weights and any example images from your research. Keep the repository private until you confirm those rights. No licence has been assigned to the original model.

1. Create a new, empty GitHub repository named `galaxy-image-generator`.
2. Run these commands **from the extracted GalaxyGAN directory**. Replace YOUR_USERNAME with your GitHub username.

```bash
git init
git add .
git commit -m "Publish GalaxyGAN inference and demo"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/galaxy-image-generator.git
git push -u origin main
```

The binary weights are roughly 33 MB, so use Git from the terminal instead of dragging the checkpoint through GitHub's browser uploader. The source repo is not itself an inference server. GitHub Pages only serves static frontend content and cannot execute this Python/TensorFlow app.

## 3. Deploy to Hugging Face Spaces

This is the simplest hosting option for the demo.

1. Create an account at https://huggingface.co/ and a new Space at https://huggingface.co/new-space.
2. Name it `galaxy-image-generator`, choose **Gradio** as the SDK, and choose CPU Basic hardware. Begin privately if you are not ready to share the weights.
3. Create a token with write access to the Space in https://huggingface.co/settings/tokens.
4. From the extracted project directory (or a clean checkout), authenticate and upload:

```bash
python -m pip install -U huggingface_hub
hf auth login

# Substitute your real Hugging Face username.
hf upload YOUR_HF_USERNAME/galaxy-image-generator . . --repo-type space \
  --exclude ".git/*" ".github/*" ".venv/*" "__pycache__/*" "**/__pycache__/*" ".env" "generated/*"
```

The command uploads the model directory, examples, app and README (including its Spaces configuration). It uses the Hub upload API rather than a normal git push for the larger weight file. The Space builds the dependencies and starts `app.py`. Monitor its build and runtime logs for errors. Open its App tab to test it, and then make the Space public if you have permission to publish the model. The URL will appear on your Space; share it in the GitHub README or portfolio.

Free CPU availability, sleeping behavior, and resource limits are subject to Hugging Face's service terms. Model inference does not require a GPU, though a busy service can benefit from additional resources.

### Optional automatic deployments

The included GitHub Actions job is opt-in and uses Hugging Face's official Hub sync action.

- In GitHub repository **Settings → Secrets and variables → Actions**, create a secret called `HF_TOKEN` with a narrowly scoped write token for the Space.
- Under Variables, create `HF_SPACE_ID` with the value `YOUR_HF_USERNAME/galaxy-image-generator`.
- Run **Deploy to Hugging Face Space** from the Actions tab, or push to `main`.

The job mirrors the GitHub repository to your Space. It does not run until the Space ID variable is set. Do not commit your access token to source control.

## 4. Docker and optional Cloud Run deployment

```bash
docker build -t galaxygan .
docker run --rm -p 7860:7860 galaxygan
```

Open http://localhost:7860. The container uses a non-root user and honours the platform's `PORT` environment variable.

You can use the same Dockerfile for Google Cloud Run, but that requires your own GCP project, billing, IAM access, and regional deployment choice. Set a budget and capacity limits before allowing public access. The image and service haven't been deployed to cloud infrastructure in this workspace.

## 5. Use the inference API

Once the app runs, its named Gradio endpoint can be called from Python:

```python
from gradio_client import Client

client = Client("http://localhost:7860/")
gallery, metadata = client.predict(1, 42, api_name="/generate")
print(metadata)
```

For a deployed Space, use `Client("YOUR_HF_USERNAME/galaxy-image-generator")` (authenticate if private). The gallery contains downloaded image paths and captions. Requests are limited to four images with one generation at a time to keep CPU resource use bounded.

## 6. Verification and limitations

- Original SavedModel files copied without weight or graph changes; SHA-256 hashes are provided.
- Tests cover model signature, output shape, distinct samples, repeatability and invalid inputs.
- The UI provides an inference endpoint, not a training endpoint.
- This release uses pinned TensorFlow and Gradio versions for reproducibility, and is a portfolio demo, not a hardened public production service. Before high-traffic deployment, review and update dependencies, add rate limits/authentication where appropriate, monitor resource usage and test under load.
- The model has no image conditioning. Image-to-image generation would need an additional inversion/conditioning method or a different trained model.

## References

- [Hugging Face Spaces configuration](https://huggingface.co/docs/hub/spaces-config-reference)
- [Hugging Face Hub CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
- [GitHub to Spaces automated sync](https://huggingface.co/docs/hub/spaces-github-actions)
- [TensorFlow SavedModel](https://www.tensorflow.org/guide/saved_model)
