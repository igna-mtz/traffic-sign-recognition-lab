"""Standalone Gradio demo for the trained GTSRB classifier."""
import hashlib
import json
import math

import gradio as gr
import torch
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

from model import CHECKPOINT, ROOT, class_names, load_model, preprocess, probabilities, quantize, scores, tensor_image

TITLE = "Traffic Sign Recognition Lab"
IMAGE_ERRORS = (OSError, ValueError, Image.DecompressionBombError)
CSS = """
.gradio-container { width: 100% !important; min-width: 0 !important; max-width: 1030px !important; margin-inline: auto !important; }
#hero { padding: clamp(16px, 4vw, 34px); border-radius: 20px; color: #f0f9ff;
        background: linear-gradient(120deg, #10243c, #164e63); }
#hero h1 { color: white; margin-top: 0; font-size: clamp(1.7rem, 5vw, 2.7rem); }
#hero p { color: #e0f2fe; margin-bottom: .35rem; }
#hero p:last-child, #hero strong { color: #a5f3fc; }
.result { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 10px 15px; }
.result h3 { margin-top: 0; }
.comparison { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); }
.comparison img { object-fit: contain !important; box-sizing: border-box; padding: 36px 10px 10px; }
.example-picker img { object-fit: contain; }
#footer { text-align: center; opacity: .8; }
@media (max-width: 520px) {
    .gradio-container .main { padding-inline: 12px !important; }
    .gradio-container .column, .gradio-container .block { min-width: 0 !important; }
    .gradio-container .row:not(.comparison) { flex-direction: column; }
    .tab-container button { padding-inline: 6px; font-size: .79rem; white-space: normal; }
    .comparison .container:has(.output-class) { padding: 8px !important; }
    .comparison .output-class { font-size: 1rem !important; overflow-wrap: anywhere; }
    .comparison dl.label { gap: 4px; font-size: .73rem; }
    .comparison .line { display: none; }
    .comparison .text { flex: 1; overflow-wrap: anywhere; }
    .comparison .confidence { flex: none; }
    .example-picker { max-height: 225px; overflow-y: auto; }
}
"""


# Gradio's release event listens for pointerup on range inputs.
SLIDER_KEYBOARD = """<script type="module">
    const keys = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
                          "Home", "End", "PageUp", "PageDown"]);
    document.addEventListener("keyup", event => {
        if (keys.has(event.key) && event.target.matches(
            '#noise input[type="range"], #blur input[type="range"]'
        )) {
            event.target.dispatchEvent(new PointerEvent("pointerup", { bubbles: true }));
        }
    });
</script>"""


def compare(original, altered):
    a = max(original, key=original.get)
    b = max(altered, key=altered.get)
    status = "Prediction changed" if a != b else "Same prediction"
    delta = (altered[a] - original[a]) * 100
    return (f"### {status}\n"
            f"The model’s confidence in **{a}** went from **{original[a]:.1%}** "
            f"to **{altered[a]:.1%}** ({delta:+.1f} percentage points).")


def degrade(x, noise, sigma):
    z = x
    if sigma:
        kernel = 2 * math.ceil(3 * sigma) + 1
        z = gaussian_blur(z, [kernel, kernel], [sigma, sigma])
    if noise:
        generator = torch.Generator().manual_seed(42)
        field = torch.rand(x.shape, generator=generator).mul(2).sub(1)
        z = z + field * (noise / 255)
    return quantize(z) if noise or sigma else x


def classify(model, image):
    if image is None:
        return None, "Select a sign or upload an image."
    try:
        x = preprocess(image)
    except IMAGE_ERRORS:
        return None, "This image could not be read. Try a PNG or JPEG."
    result = scores(probabilities(model, x)[0].tolist())
    winner = max(result, key=result.get)
    return result, f"### {winner}\nModel confidence **{result[winner]:.1%}**"


def natural_result(model, image, noise, sigma):
    if image is None:
        return None, None, None, None, "Select a sign or upload an image."
    try:
        x = preprocess(image)
    except IMAGE_ERRORS:
        return None, None, None, None, "This image could not be read. Try a PNG or JPEG."
    z = degrade(x, noise, sigma)
    p, q = (scores(row.tolist()) for row in probabilities(model, torch.cat([x, z])))
    return tensor_image(x), p, tensor_image(z), q, compare(p, q)


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def load_benchmark():
    directory = ROOT / "adversarial_benchmark"
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["checkpoint_sha256"] != hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest():
            raise ValueError("Checkpoint hash differs")
        if not manifest["cases"] or not manifest["levels"] or not manifest["methods"]:
            raise ValueError("Missing benchmark choices")
        images = {"accuracy.png": read_image(directory / "accuracy.png")}
        for case in manifest["cases"]:
            if case["label"] != class_names[case["label_id"]]:
                raise ValueError("Invalid benchmark label")
            scores(case["clean_probs"])
            filenames = [case["clean"]]
            for method in manifest["methods"]:
                for level in manifest["levels"]:
                    variant = case["variants"][method][str(level)]
                    scores(variant["probs"])
                    filenames.append(variant["image"])
            for name in filenames:
                images[name] = read_image(directory / name)
                if images[name].size != (64, 64):
                    raise ValueError(f"Invalid benchmark image size for {name}")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise RuntimeError(f"Invalid benchmark in {directory}. Restore the runtime assets. {error}") from error
    return manifest, images


def benchmark_result(manifest, images, case_id, method, level):
    case = manifest["cases"][int(case_id)]
    variant = case["variants"][method][str(level)]
    clean, altered = images[case["clean"]], images[variant["image"]]
    change = max(abs(a - b) for a, b in zip(clean.tobytes(), altered.tobytes(), strict=True))
    p, q = scores(case["clean_probs"]), scores(variant["probs"])
    summary = compare(p, q)
    return clean, p, altered, q, (
        f"{summary}\n\nCorrect sign **{case['label']}** · Official test image #{case['index']}  \n"
        f"Maximum RGB channel change **{change}/255** · Allowed **{level}/255**"
    )


def image_pair(initial, second_label):
    original, original_scores, modified, modified_scores, summary = initial
    outputs = []
    with gr.Row(elem_classes="comparison"):
        for image, prediction, label in [
            (original, original_scores, "Original input"),
            (modified, modified_scores, second_label),
        ]:
            with gr.Column(min_width=0):
                outputs.append(gr.Image(
                    image, label=label, height="clamp(150px, 30vw, 216px)",
                    format="png", interactive=False, min_width=0, buttons=[],
                ))
                outputs.append(gr.Label(
                    prediction, num_top_classes=5, label="Top five predictions",
                    show_label=False, min_width=0,
                ))
    return [*outputs, gr.Markdown(summary, elem_classes="result")]


def build_demo():
    model = load_model()
    manifest, benchmark_images = load_benchmark()
    examples = sorted((ROOT / "external_examples").glob("*.png"))
    first = read_image(ROOT / "external_examples" / "stop.png")

    def picker(target):
        gallery = gr.Gallery(
            [(str(path), path.stem.replace("_", " ").title()) for path in examples],
            label="Wikimedia examples", columns=5,
            rows=None, height="auto", object_fit="contain", allow_preview=False,
            elem_classes="example-picker",
        )

        def choose(event: gr.SelectData):
            return read_image(examples[event.index]) if event.selected else gr.skip()

        gallery.select(choose, outputs=target, trigger_mode="always_last", api_visibility="private")

    def classify_image(image):
        return classify(model, image)

    def update_natural(image, noise, blur):
        return natural_result(model, image, noise, blur)

    def update_benchmark(case, method, level):
        return benchmark_result(manifest, benchmark_images, case, method, level)

    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown(
            f"# {TITLE}\nClassify a sign and see how noise, blur, and model-aware perturbations change the result.\n\n"
            "**98.30% official GTSRB test accuracy** · **43 classes** · **CNN trained from scratch**",
            elem_id="hero",
        )
        with gr.Tab("Classifier"):
            prediction, heading = classify_image(first)
            with gr.Row():
                source = gr.Image(first, type="pil", label="Upload or choose a traffic sign",
                                  height=245, format="png", sources=["upload"])
                with gr.Column():
                    summary = gr.Markdown(heading, elem_classes="result")
                    top = gr.Label(prediction, num_top_classes=5, label="Top five predictions")
            picker(source)
            source.change(classify_image, source, [top, summary], trigger_mode="always_last",
                          api_visibility="private")
        with gr.Tab("Noise & Blur"):
            gr.Markdown(
                "Choose or upload a sign and move either slider. **Noise adds random grain. "
                "Blur softens edges and digits.** The same model classifies both images so you "
                "can see whether its answer changes. Set both sliders to zero for the original."
            )
            with gr.Row():
                source = gr.Image(first, type="pil", label="Upload or choose a traffic sign",
                                  height=175, format="png", sources=["upload"])
                with gr.Column():
                    noise = gr.Slider(0, 32, value=0, step=1, label="Noise strength (± RGB levels out of 255)",
                                      elem_id="noise")
                    blur = gr.Slider(0, 4, value=0, step=.25, label="Blur strength (σ in pixels)",
                                     elem_id="blur")
            outputs = image_pair(update_natural(first, 0, 0), "Perturbed input")
            picker(source)
            gr.on([source.change, noise.release, blur.release], update_natural, [source, noise, blur],
                  outputs, trigger_mode="always_last", api_visibility="private")
            with gr.Accordion("Noise and blur accuracy on the official test set", open=False):
                with gr.Row():
                    for label, file in [("Uniform noise", "noise_robustness.png"), ("Gaussian blur", "blur_robustness.png")]:
                        gr.Image(read_image(ROOT / file), label=label, interactive=False, buttons=[])
        with gr.Tab("Adversarial"):
            gr.Markdown(
                "Choose a test sign, a method, and a pixel-change budget. "
                "**FGSM makes one model-guided step. PGD makes several.** "
                "Compare the original with the precomputed image to see whether a small change "
                "can alter the prediction. A budget of zero shows the original in both panels."
            )
            cases = [(c["label"], str(i)) for i, c in enumerate(manifest["cases"])]
            with gr.Row():
                case = gr.Dropdown(cases, value="0", label="Benchmark image", filterable=False)
                method = gr.Radio(manifest["methods"], value="FGSM", label="Method")
                level = gr.Radio(manifest["levels"], value=8, label="Budget (RGB levels / 255)")
            outputs = image_pair(update_benchmark("0", "FGSM", 8), "Precomputed input")
            gr.on([case.input, method.input, level.input], update_benchmark, [case, method, level],
                  outputs, trigger_mode="always_last", api_visibility="private")
            with gr.Accordion(f"Accuracy on {manifest['evaluation_count']} randomly sampled test images", open=False):
                gr.Image(benchmark_images["accuracy.png"], label="FGSM and PGD accuracy",
                         interactive=False, buttons=[])
                gr.Markdown(f"The chart uses the full random subset (seed {manifest['seed']}). The image picker shows selected examples from that subset.")
        gr.Markdown("For educational use only. Keep this demo out of driving decisions.", elem_id="footer")
    return demo.queue(max_size=32)


if __name__ == "__main__":
    build_demo().launch(css=CSS, head=SLIDER_KEYBOARD, theme=gr.themes.Soft(), max_file_size="10mb")
