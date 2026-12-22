"""Event-level scores and the synthetic benchmark."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

from .config import PipelineConfig
from .detection import characterize, step_maps
from .learning import events_from_probability, normalize, pick_device, predict, train
from .preprocessing import preprocess
from .synthetic import SyntheticConfig, generate

MAX_DISTANCE_PX = 5.0
MAX_FRAME_ERROR = 3


def count_matches(found, truth) -> int:
    """One-to-one matching of ``(frame, y, x)`` events within the tolerances."""
    if not found or not truth:
        return 0
    f, t = np.asarray(found, float), np.asarray(truth, float)
    distance = np.hypot(f[:, None, 1] - t[None, :, 1], f[:, None, 2] - t[None, :, 2])
    allowed = (distance <= MAX_DISTANCE_PX) & (
        np.abs(f[:, None, 0] - t[None, :, 0]) <= MAX_FRAME_ERROR
    )
    rows, cols = linear_sum_assignment(np.where(allowed, distance, 1e6))
    return int(allowed[rows, cols].sum())


def score(found_lists, truth_lists) -> dict:
    """Precision, recall and F1 pooled over all recordings."""
    tp = sum(count_matches(f, t) for f, t in zip(found_lists, truth_lists))
    found = sum(map(len, found_lists))
    truth = sum(map(len, truth_lists))
    return {
        "precision": tp / found if found else 0.0,
        "recall": tp / truth if truth else 0.0,
        "f1": 2 * tp / (found + truth) if found + truth else 0.0,
        "true_positives": tp,
        "detections": found,
        "events": truth,
    }


def best_threshold(detector, items, truths, candidates) -> tuple[float, float]:
    scores = [score([detector(i, c) for i in items], truths)["f1"] for c in candidates]
    best = int(np.argmax(scores))
    return candidates[best], scores[best]


def _pixel_features(filtered, maps) -> np.ndarray:
    columns = [maps.height, maps.z_score, filtered.std(axis=0), filtered[-7:].mean(axis=0)]
    columns.append(filtered[-7:].mean(axis=0) - filtered[:7].mean(axis=0))
    return np.stack([c.ravel() for c in columns], axis=1)


def _regions_to_events(mask, frames, min_pixels=3):
    labels, count = label(mask)
    events = []
    for i in range(1, count + 1):
        ys, xs = np.nonzero(labels == i)
        if len(ys) >= min_pixels:
            events.append((float(np.median(frames[ys, xs])), float(ys.mean()), float(xs.mean())))
    return events


def run_benchmark(
    *,
    recordings: tuple[int, int, int] = (40, 10, 30),
    steps: int = 600,
    base: int = 8,
    levels: int = 4,
    seed: int = 0,
    device: str = "auto",
    synthetic: SyntheticConfig = SyntheticConfig(),
):
    """Compare four detectors on independent synthetic train/val/test recordings.

    Every method sees the same preprocessed data, and every operating threshold
    is chosen on the validation recordings only. Returns ``(report, u_net)``.
    """
    import torch
    from sklearn.ensemble import RandomForestClassifier

    from .model import FCN3D, ResUNet3D

    # The z-score threshold is tuned below, so the mask starts permissive.
    config = replace(PipelineConfig(), min_step_height=0.0, z_threshold=1.0)
    chosen = pick_device(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    print(f"device: {chosen}; recordings (train, val, test): {recordings}")

    def make(count):
        items = []
        for _ in range(count):
            stack, labels, events = generate(rng, synthetic)
            filtered = normalize(preprocess(stack, config)[0])
            items.append((filtered, labels, events))
        return items

    train_set, val_set, test_set = (make(n) for n in recordings)
    val_truth, test_truth = [i[2] for i in val_set], [i[2] for i in test_set]
    results = {}

    def finish(name, detector, val_items, test_items, candidates):
        threshold, val_f1 = best_threshold(detector, val_items, val_truth, candidates)
        found = [detector(i, threshold) for i in test_items]
        results[name] = {
            "threshold": float(threshold),
            "validation_f1": val_f1,
            **score(found, test_truth),
        }
        print(f"{name}: {results[name]}")

    # 1. Step-response detector
    val_maps = [(v[0], step_maps(v[0], config)) for v in val_set]
    test_maps = [(v[0], step_maps(v[0], config)) for v in test_set]

    def step_detector(item, threshold):
        filtered, maps = item
        maps = replace(maps, mask=maps.mask & (maps.z_score > threshold))
        events, _ = characterize(filtered, maps, config)
        return [(e["bind_frame"], e["y_px"], e["x_px"]) for e in events]

    finish("step_response", step_detector, val_maps, test_maps, list(np.arange(1, 6.1, 0.25)))

    # 2. Random forest on per-pixel features
    features, targets = [], []
    for filtered, labels, _ in train_set:
        x = _pixel_features(filtered, step_maps(filtered, config))
        y = labels[-1].ravel()
        negative = rng.choice(np.flatnonzero(y == 0), 1500, replace=False)
        keep = np.concatenate([np.flatnonzero(y), negative])
        features.append(x[keep])
        targets.append(y[keep])
    forest = RandomForestClassifier(
        200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed
    ).fit(np.concatenate(features), np.concatenate(targets))

    def forest_items(items):
        return [
            (forest.predict_proba(_pixel_features(f, m))[:, 1].reshape(m.height.shape), m.frame)
            for f, m in items
        ]

    probabilities = list(np.arange(0.1, 0.96, 0.05))
    finish(
        "random_forest",
        lambda item, threshold: _regions_to_events(item[0] > threshold, item[1]),
        forest_items(val_maps),
        forest_items(test_maps),
        probabilities,
    )

    # 3 and 4. Networks
    networks = {"fcn_3d": FCN3D(2 * base), "res_unet_3d": ResUNet3D(base, levels)}
    histories, parameters = {}, {}
    for name, model in networks.items():
        parameters[name] = sum(p.numel() for p in model.parameters())
        print(f"training {name} ({parameters[name]:,} parameters)")

        def validate(m):
            maps = [predict(m, v[0], chosen) for v in val_set]
            return best_threshold(events_from_probability, maps, val_truth, probabilities)[1]

        histories[name] = train(
            model, train_set, validate, steps=steps, seed=seed, device=chosen
        )
        finish(
            name,
            events_from_probability,
            [predict(model, v[0], chosen) for v in val_set],
            [predict(model, v[0], chosen) for v in test_set],
            probabilities,
        )

    report = {
        "data": "synthetic recordings only; not a measure of accuracy on real recordings",
        "matching": {"max_distance_px": MAX_DISTANCE_PX, "max_frame_error": MAX_FRAME_ERROR},
        "settings": {
            "recordings_train_val_test": list(recordings),
            "training_steps": steps,
            "base_channels": base,
            "levels": levels,
            "seed": seed,
            "synthetic": asdict(synthetic),
        },
        "parameters": parameters,
        "test_results": results,
        "training_history": histories,
    }
    return report, networks["res_unet_3d"]
