from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from sprmff import PipelineConfig
from sprmff.detection import detect, step_maps
from sprmff.evaluation import count_matches, score
from sprmff.io import load_sequence
from sprmff.preprocessing import noise_statistics, preprocess
from sprmff.synthetic import SyntheticConfig, generate


def write_frames(folder, frames, name="dat{:d}.tiff"):
    for i, frame in enumerate(frames, start=1):
        Image.fromarray(frame).save(folder / name.format(i))


def test_frames_are_sorted_by_number(tmp_path):
    write_frames(tmp_path, [np.full((4, 5), i, np.uint16) for i in range(1, 13)], "a ({}).tif")
    stack = load_sequence(tmp_path)
    assert stack.dtype == np.uint16
    assert stack[:, 0, 0].tolist() == list(range(1, 13))
    assert len(load_sequence(tmp_path, max_frames=3)) == 3


def test_bad_frames_are_errors(tmp_path):
    write_frames(tmp_path, [np.zeros((4, 5), np.uint16), np.zeros((5, 5), np.uint16)])
    with pytest.raises(ValueError, match="shape"):
        load_sequence(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_sequence(tmp_path / "missing")


def test_preprocessing_removes_background_and_drift_without_changing_input():
    y, x = np.mgrid[0:80, 0:80]
    t = np.arange(30)[:, None, None]
    stack = (1000 + 3 * x + 2 * y + 0.5 * t + 0.05 * t**2).astype(np.float32)
    original = stack.copy()
    filtered, _ = preprocess(stack, PipelineConfig())
    assert np.array_equal(stack, original)
    assert np.abs(filtered).max() < 0.5


def test_step_maps_match_direct_calculation():
    data = np.random.default_rng(0).normal(0, 50, (24, 20, 22)).astype(np.float32)
    config = replace(PipelineConfig(), scales=(1.0,), step_window=4)
    maps = step_maps(data, config)
    direct = np.zeros(data.shape)
    for t in range(4, 20):
        direct[t] = data[t : t + 4].mean(axis=0) - data[t - 4 : t].mean(axis=0)
    assert np.allclose(maps.height, direct.max(axis=0), atol=1e-3)
    assert np.array_equal(maps.frame, direct.argmax(axis=0))


def test_known_particle_is_found():
    rng = np.random.default_rng(1)
    stack = rng.normal(2000, 20, (40, 96, 96)).astype(np.float32)
    y, x = np.mgrid[0:96, 0:96]
    stack[18:] += 200 * np.exp(-((y - 40) ** 2 + (x - 60) ** 2) / 8)
    filtered, _ = preprocess(stack, PipelineConfig())
    events, traces, _ = detect(filtered, PipelineConfig())
    best = events[0]
    assert abs(best["x_px"] - 60) < 1 and abs(best["y_px"] - 40) < 1
    assert abs(best["bind_frame"] - 18) <= 2
    assert best["r_squared"] > 0.9
    assert traces[0].shape == (40,)


def test_merging_joins_only_simultaneous_neighbours():
    stack = np.random.default_rng(4).normal(0, 5, (40, 120, 120)).astype(np.float32)
    for frame, y, x in [(12, 30, 30), (12, 30, 42), (28, 42, 30), (12, 90, 90)]:
        stack[frame:, y - 2 : y + 3, x - 2 : x + 3] += 200
    separate = replace(PipelineConfig(), scales=(1.0,))
    assert len(detect(stack, separate)[0]) == 4
    merged = detect(stack, replace(separate, merge_distance_px=15))[0]
    assert len(merged) == 3
    assert [e["id"] for e in merged] == [1, 2, 3]


def test_short_recording_is_rejected():
    with pytest.raises(ValueError, match="frames"):
        step_maps(np.zeros((14, 20, 20), np.float32), PipelineConfig())


def test_noise_statistics_match_numpy():
    stack = np.random.default_rng(2).normal(100, 5, (20, 16, 16)).astype(np.float32)
    drift = np.zeros(20, np.float32)
    result = noise_statistics(stack, stack, drift)
    differences = np.diff(stack.astype(np.float64), axis=0)
    expected = 10 * np.log10(stack.var(axis=0).mean() / (differences.var(axis=0).mean() / 2))
    assert result["snr_db"] == pytest.approx(expected, abs=1e-4)
    assert result["temporal_noise_std"] == pytest.approx(differences.std(), rel=1e-6)


def test_synthetic_particles_stay_in_place():
    _, labels, events = generate(np.random.default_rng(3), SyntheticConfig(size=96))
    assert events
    assert (np.diff(labels.astype(int), axis=0) >= 0).all()
    for frame, y, x in events:
        assert labels[frame - 1, y, x] == 0
        assert labels[frame:, y, x].all()


def test_event_matching_is_one_to_one():
    truth = [(10, 20.0, 20.0), (15, 60.0, 60.0)]
    found = [(10, 21.0, 20.0), (11, 20.0, 21.0), (30, 60.0, 60.0)]
    assert count_matches(found, truth) == 1
    result = score([found], [truth])
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == pytest.approx(1 / 2)
    assert score([[]], [[]])["f1"] == 0.0
