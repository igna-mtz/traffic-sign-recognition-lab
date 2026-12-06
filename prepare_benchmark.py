"""Reproduce the fixed benchmark from the official GTSRB test split on CPU."""
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import GTSRB

from model import CHECKPOINT, ROOT, TEST_TRANSFORM, class_names, load_model, probabilities, quantize, tensor_image

LEVELS = [0, 2, 4, 8, 16]
METHODS = ["FGSM", "PGD"]
PGD_STEPS = 5
SEED = 1337
COUNT = 512


def perturb(model, x, labels, epsilon, method):
    if epsilon == 0:
        return x
    steps = 1 if method == "FGSM" else PGD_STEPS
    step_size = epsilon if method == "FGSM" else epsilon / 2
    z = x.clone()
    for _ in range(steps):
        z.requires_grad_(True)
        loss = F.cross_entropy(model(z), labels, reduction="sum")
        gradient, = torch.autograd.grad(loss, z)
        z = z.detach() + step_size * gradient.sign()
        z = (x + (z - x).clamp(-epsilon, epsilon)).clamp(0, 1)
    return quantize(z)


def prepare():
    dataset = GTSRB(ROOT / "data", split="test", download=True, transform=TEST_TRANSFORM)
    ids = np.random.default_rng(SEED).choice(len(dataset), COUNT, replace=False).tolist()
    loader = DataLoader(Subset(dataset, ids), batch_size=32)
    model = load_model()
    out = ROOT / "adversarial_benchmark"
    out.mkdir(exist_ok=True)
    results = {m: {k: {"correct": 0, "flipped": 0} for k in LEVELS} for m in METHODS}
    examples = []
    clean_correct = 0

    for batch, (x, labels) in enumerate(loader):
        clean = probabilities(model, x)
        clean_ok = clean.argmax(1).eq(labels)
        clean_correct += clean_ok.sum().item()
        records = {
            j: {
                "index": ids[batch * loader.batch_size + j],
                "label_id": labels[j].item(),
                "label": class_names[labels[j].item()],
                "pixels": x[j],
                "clean_probs": clean[j].tolist(),
                "variants": {method: {} for method in METHODS},
            }
            for j in clean_ok.nonzero(as_tuple=True)[0].tolist()
        }
        for method in METHODS:
            for level in LEVELS:
                z = perturb(model, x, labels, level / 255, method)
                q = probabilities(model, z)
                correct = q.argmax(1).eq(labels)
                results[method][level]["correct"] += correct.sum().item()
                results[method][level]["flipped"] += (clean_ok & ~correct).sum().item()
                for j, record in records.items():
                    record["variants"][method][str(level)] = {"pixels": z[j], "probs": q[j].tolist()}
        examples.extend(records.values())
        print(f"Evaluated {min((batch + 1) * loader.batch_size, COUNT)}/{COUNT}", flush=True)

    # Keep one representative per class and favor visible prediction changes.
    representatives = {}
    for case in sorted(examples, key=lambda case: case["index"]):
        label_id = case["label_id"]
        old = representatives.get(label_id)

        def flips(record):
            return sum(
                np.argmax(record["variants"][method]["8"]["probs"]) != label_id
                for method in METHODS
            )

        if old is None or flips(case) > flips(old):
            representatives[label_id] = case
    distinct = [representatives[key] for key in sorted(representatives)]
    positions = np.linspace(0, len(distinct) - 1, min(10, len(distinct)), dtype=int)
    cases = [distinct[pos] for pos in positions]
    for i, case in enumerate(cases):
        clean = f"case_{i}_clean.png"
        tensor_image(case.pop("pixels")).save(out / clean)
        case["clean"] = clean
        for method, variants in case["variants"].items():
            for level, variant in variants.items():
                filename = f"case_{i}_{method.lower()}_{level}.png"
                tensor_image(variant.pop("pixels")).save(out / filename)
                variant["image"] = filename

    accuracy = {m: [results[m][k]["correct"] / COUNT for k in LEVELS] for m in METHODS}
    success = {m: [results[m][k]["flipped"] / clean_correct for k in LEVELS] for m in METHODS}
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for method in METHODS:
        ax.plot(LEVELS, np.array(accuracy[method]) * 100, marker="o", label=method)
    ax.set(xlabel="Maximum RGB channel change (levels / 255)", ylabel="Accuracy (%)",
           title=f"Official GTSRB test subset · {COUNT} images", ylim=(0, 102), xticks=LEVELS)
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(out / "accuracy.png", dpi=160)
    plt.close(fig)
    manifest = {
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "evaluation_count": COUNT,
        "clean_correct": clean_correct,
        "seed": SEED,
        "levels": LEVELS,
        "methods": METHODS,
        "pgd_steps": PGD_STEPS,
        "accuracy": accuracy,
        "attack_success_rate": success,
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
