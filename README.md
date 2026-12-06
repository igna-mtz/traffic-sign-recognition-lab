---
title: Traffic Sign Recognition Lab
emoji: 🚦
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 6.5.1
python_version: "3.12"
app_file: app.py
suggested_hardware: cpu-basic
---

# Traffic Sign Recognition Lab

A Universitat de Barcelona computer vision mini-project. Classify a cropped German traffic sign, compare noise and blur, or explore fixed FGSM and PGD results. For educational use only.

## Run locally

```bash
uv sync --locked
uv run python app.py
```

Open http://127.0.0.1:7860. Python 3.12 and the dependencies are pinned by `.python-version` and `uv.lock`. The app loads the included checkpoint once on CPU and uses local assets. `app.py` is the canonical entry point.

## Model and evaluation

The VGG-style CNN was trained from scratch for 15 epochs. The training notebook uses a stratified track-level validation split and selects the checkpoint by validation accuracy. Evaluation converts to RGB, resizes to 64 × 64 with bilinear interpolation, and scales channels to [0, 1] without mean/std normalization. Logits are converted to probabilities with softmax over the 43 GTSRB classes.

- **Clean test accuracy** was reproduced on the official 12,630-image test split using the included checkpoint. It classified 12,415 correctly (**98.30%**). Accuracy is the fraction of inputs classified as their ground-truth class.
- **Historical natural robustness plots** use all 12,630 official test images. Uniform noise used per-channel samples from [−ε, ε], clipped to [0, 1], with ε given by 0, 1, 2, 4, 8, 16, and 32 divided by 255. The notebook did not record a seed for aggregate noise; seed 42 selected its illustrated examples. Gaussian blur used σ of 0, 0.5, 1, 2, 3, and 4 model-input pixels, with kernel width 2⌈3σ⌉ + 1 for positive σ. The interactive tab uses one fixed noise field (seed 42) and rounds the resulting pixels to the displayed RGB values before inference. It applies blur before noise when both are active.
- **Adversarial benchmark** uses 512 official test images drawn uniformly without replacement via NumPy's default generator with seed 1337. The clean baseline is 506/512 (**98.83%**). Untargeted FGSM uses one step and PGD uses five steps of ε/2 starting at the clean image. Both use the ground-truth loss and an L∞ budget of 0, 2, 4, 8, or 16 RGB levels out of 255. Inference uses the same rounded RGB pixels saved in the PNGs. The 10 illustrated cases are clean-correct selections chosen for class variety and prediction changes. Aggregate accuracy uses all 512 images. Attack success rate counts clean-correct images that become incorrect, divided by 506. At budget 8/255, accuracy was **29.10% FGSM / 3.71% PGD** and attack success rate was **70.55% FGSM / 96.25% PGD**. The manifest contains all levels and the checkpoint SHA-256.

To regenerate the benchmark on CPU, run `uv run python prepare_benchmark.py`. Torchvision downloads the official test archives to the ignored `data/` directory on first use. The public app reads the precomputed outputs and validates that all referenced assets exist. Wikimedia Commons illustration source URLs are recorded in the download cell output of `robustness_experiments.ipynb`.

## Deploy to Hugging Face Spaces

1. Create a Space with the **Gradio** SDK and **CPU Basic** hardware.
2. Upload these files and directories to the repository root, preserving paths.

   ```text
   README.md
   requirements.txt
   app.py
   model.py
   best_model.pth
   external_examples/
   adversarial_benchmark/
   noise_robustness.png
   blur_robustness.png
   ```

3. Commit the upload. Spaces reads the metadata at the top of this README, installs the pinned dependencies, and starts `app.py`. When the Space shows **Running**, check all three tabs and use the Space URL for the presentation QR code.

The requirements use the locked Python 3.12 CPU wheels for the Linux x86-64 Space. Keep the CPU wheel URLs in sync with `uv.lock` when updating PyTorch. The Space configuration and dependency install are documented by Hugging Face. [Configuration](https://huggingface.co/docs/hub/spaces-config-reference) · [Dependencies](https://huggingface.co/docs/hub/spaces-dependencies)

## Academic files

- `train_model.ipynb`, `training_curves.png`, and `confusion_matrix.png` record training and evaluation.
- `robustness_experiments.ipynb` (formerly `Untitled0.ipynb`), `noise_*.png`, and `blur_*.png` preserve the natural robustness experiments.
- `Traffic_Sign_Lab.ipynb` preserves the earlier Colab application and benchmark work. Its historical write cells target the former app and script.
- `Miniproject template (4).pptx` is the university presentation template.

## Report and presentation figures

`plots.ipynb` collects the training, clean evaluation, natural robustness and adversarial figures. Run it from the project directory to display the original plots and export `figures/adversarial_example.png` from the saved benchmark. `memoria_prompt.txt` and `presentation_prompt.txt` contain the two writing handoffs.

## Data and image credits

The GTSRB evaluation and selected benchmark illustrations use data from Johannes Stallkamp, Marc Schlipsing, Jan Salmen, and Christian Igel, “The German Traffic Sign Recognition Benchmark: A Multi-class Classification Competition,” IJCNN 2011. The illustrated test crops were resized and, where labeled, perturbed for this project. Download the full dataset from the [official benchmark distribution](https://github.com/houbensebastian/GermanTrafficSignBenchmarks). The individual Wikimedia Commons illustration credits are in [external_examples/SOURCES.md](external_examples/SOURCES.md).

The university presentation template is supplied separately through the course.
