"""Automated verification suite for Intel Scene Classification AI."""

import ast
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_utils import (  # noqa: E402
    SimpleCNN,
    SimpleFFNN,
    extract_conv1_feature_maps,
    get_transform,
    load_checkpoint_state,
    predict_image,
    predict_probs,
)

CLASSES = sorted(["buildings", "forest", "glacier", "mountain", "sea", "street"])


def test_models_forward_and_rgb_safety():
    device = torch.device("cpu")
    cnn = SimpleCNN(num_classes=6).to(device)
    ffnn = SimpleFFNN(num_classes=6).to(device)

    rgba_img = Image.new("RGBA", (150, 150), color=(30, 120, 200, 255))
    gray_img = Image.new("L", (150, 150), color=128)

    for img in (rgba_img, gray_img):
        probs_cnn = predict_probs(img, cnn, device)
        probs_ffnn = predict_probs(img, ffnn, device)
        assert probs_cnn.shape == (6,)
        assert probs_ffnn.shape == (6,)
        assert np.isclose(probs_cnn.sum(), 1.0, atol=1e-5)
        assert np.isclose(probs_ffnn.sum(), 1.0, atol=1e-5)

        label, conf = predict_image(img, cnn, device, CLASSES)
        assert label in CLASSES
        assert 0.0 <= conf <= 1.0


def test_extract_conv1_feature_maps_shape():
    device = torch.device("cpu")
    cnn = SimpleCNN(num_classes=6).to(device)
    img = Image.new("RGB", (224, 224), color=(100, 150, 200))
    fmaps = extract_conv1_feature_maps(cnn, img, device)
    assert tuple(fmaps.shape) == (32, 224, 224)


def test_saved_weights_load_and_infer_deterministically():
    device = torch.device("cpu")
    cnn_path = ROOT / "models" / "cnn_model_weights.pth"
    ffnn_path = ROOT / "models" / "ffnn_model_weights.pth"
    assert cnn_path.exists(), f"Missing {cnn_path}"
    assert ffnn_path.exists(), f"Missing {ffnn_path}"

    cnn = SimpleCNN(num_classes=6).to(device)
    ffnn = SimpleFFNN(num_classes=6).to(device)
    cnn.load_state_dict(load_checkpoint_state(cnn_path, device))
    ffnn.load_state_dict(load_checkpoint_state(ffnn_path, device))

    sample = next((ROOT / "data" / "seg_test" / "seg_test" / "forest").glob("*.jpg"))
    img = Image.open(sample)

    p1 = predict_probs(img, cnn, device)
    p2 = predict_probs(img, cnn, device)
    assert np.allclose(p1, p2, atol=1e-6)
    label, conf = predict_image(img, cnn, device, CLASSES)
    assert label == "forest", f"Expected trained CNN to recognize sample forest image, got {label}"
    assert conf > 0.5


def test_app_hygiene_and_syntax():
    app_src = (APP_DIR / "app.py").read_text(encoding="utf-8")
    ast.parse(app_src)
    assert "np.random.dirichlet" not in app_src
    assert "MODEL_PATH_CNN" not in app_src
    assert "'Visualization'" in app_src
    assert app_src.count("st.pyplot(") <= app_src.count("plt.close(")


def test_notebook_fixes_present():
    nb = json.loads((ROOT / "notebooks" / "Project.ipynb").read_text(encoding="utf-8"))
    sources = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "eval_dataset = ImageFolder(TRAIN_DIR, transform=val_test_transform)" in sources
    assert "Subset(eval_dataset, list(val_idx))" in sources
    assert "best_state_dict" in sources
    assert "MODELS_OUT_DIR" in sources
