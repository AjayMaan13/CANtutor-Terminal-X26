"""Is this held sound a hesitation? A small network on the speech model's own audio features.

An optional replacement for asking Whisper to decode each held sound (CUT_FILLER_CLASSIFIER=1,
base.en only; finding where it starts
still takes a decode). Trained and scored by ml/filler_classifier.py on synthesized speech, so how it does
on real recordings has not been measured. Runs in numpy; training needs PyTorch, this doesn't.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("filler_weights.npz")
MODEL = "base.en"  # the features it was trained on


def embed(model, snippet: np.ndarray) -> np.ndarray:
    """Whisper's encoder output, averaged over the frames that hold the snippet."""
    features = model.feature_extractor(snippet)
    full = np.zeros((features.shape[0], 3000), np.float32)  # the encoder takes 30 s at a time
    full[:, : min(3000, features.shape[1])] = features[:, :3000]
    encoded = np.array(model.model.encode(_storage(full[None]), to_cpu=False))[0]  # (1500 x 20 ms, width)
    return encoded[: max(1, int(np.ceil(snippet.size / 16000 * 50)))].mean(axis=0)


def _storage(features: np.ndarray):
    import ctranslate2

    return ctranslate2.StorageView.from_array(np.ascontiguousarray(features))


@lru_cache(maxsize=1)
def _weights() -> dict:
    with np.load(WEIGHTS) as data:
        return dict(data)


def score(features: np.ndarray) -> float:
    """Above 0: a hesitation."""
    w = _weights()
    hidden = np.maximum(w["w1"] @ ((features - w["mean"]) / w["std"]) + w["b1"], 0)
    return float((w["w2"] @ hidden + w["b2"])[0])


def is_hesitation(model, snippet: np.ndarray) -> bool:
    return score(embed(model, snippet)) > 0
