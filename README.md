# SPRM-FF: single-particle detection in surface plasmon resonance microscopy

This repository contains the image-analysis code for a study of single silica
nanoparticles on Au and Au-TiO₂ sensors, imaged by surface plasmon resonance
microscopy (SPRM). It finds particles that bind to the sensor in a sequence of
camera frames and reports where and when each one bound, and how clear its signal
is.

It has two separate parts:

1. **Step-response detector.** This classical signal-processing method produced
   the event counts for the real recordings. It needs no training.
2. **3D residual U-Net with dual-attention gates.** This is the network described
   in the paper, with training code and a benchmark against three other methods on
   synthetic recordings. It has not been trained or tested on the real recordings,
   because they have no ground-truth labels.

The optical and quantum models in the paper (Fresnel and coupled-mode theory,
jellium, and the discrete particle model) are not part of this code.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/gr7-cipher/SPRM-FF.git
cd SPRM-FF
pip install -e .                      # detector only
pip install -e ".[video,learning,dev]"  # also video, network and tests
```

## Detecting particles in a recording

```bash
python -m sprmff detect data/200nm -o output/200nm
```

The folder must hold one TIFF file per frame; see [data/README.md](data/README.md).
The command writes:

| File | Content |
|---|---|
| `events.csv` | one row per event: position, binding frame, step height, confidence |
| `summary.json` | counts, noise statistics and every setting used |
| `detection_map.png` | events on the last frame, z-score map and step map |
| `binding_kinetics.png` | events over time |
| `step_responses.png` | time traces of the clearest events with the fitted step |

Useful options are `--max-frames`, `--video`, `--z-threshold`, `--min-step-height`,
`--min-step-quality` and `--merge-distance-px`. Run `python -m sprmff detect --help` for the full list.

### How it works

1. Fit a second-order polynomial to the mean intensity over time and subtract it (drift).
2. Subtract the per-pixel median of the first 5 frames (static background).
3. Subtract a wide Gaussian blur (σ = 50 px) from each frame, then average over 3 frames in time.
4. For each pixel, find the largest difference between the mean of 7 frames after
   and 7 frames before any time point, at three levels of spatial smoothing.
5. Convert that map to a local z-score (Gaussian window, σ = 30 px). Keep pixels with
   z > 3 and a step above 40 counts.
6. Group the pixels into regions and measure each region.

The confidence *C* is `(mean z / 10) x (step quality / 3) x min(1, pixels / 5)`,
limited to 0-1. Step quality is the step height divided by the standard deviation
of the time trace. *C* is a ranking score, not a probability, and *C* > 0.3 is
called high confidence.

## Results on the real recordings

Default settings; the full output is in [`results/recordings`](results/recordings).

| Recording | Frames | Events | High confidence | Field SNR (dB) | Mean confidence | Mean peak step (counts) | Mean whole-record step (counts) | Events with no net rise |
|---|---|---|---|---|---|---|---|---|
| `40nm` | 500 | 24 | 9 | -0.30 | 0.186 | 53.4 | 18.4 | 7 |
| `80nm` | 500 | 113 | 50 | -0.41 | 0.301 | 51.7 | 44.1 | 7 |
| `100nm` | 291 | 582 | 35 | 4.00 | 0.108 | 531.6 | 187.2 | 156 |
| `200nm` | 306 | 260 | 165 | 2.84 | 0.358 | 51.2 | 52.9 | 1 |

*Field SNR* compares the temporal variance of the whole filtered image with the
frame-to-frame noise. *Peak step* is the largest 7-frame step, averaged over the
region. *Whole-record step* is the mean after binding minus the mean before it.

Points to keep in mind:

- **These are candidate events.** There are no ground-truth labels, so the counts
  say nothing about precision or recall.
- **One particle can be counted more than once.** Diffraction fringes can pass the
  threshold as separate regions that appear in the same frame. Merging events within
  20 px and 3 frames of each other (`--merge-distance-px 20`) leaves 22, 72, 496 and
  137 events for 40, 80, 100 and 200 nm. If the binding frames are shuffled at random,
  the same merging leaves about 24, 111, 516 and 254, so most of the reduction at 80
  and 200 nm is not chance.
- **Some candidates are not lasting steps.** The last column counts events whose
  signal, averaged over the whole recording, does not rise after "binding". To drop
  weak steps, use `--min-step-quality 1`.
- **Step heights are not a clean measure of size.** The 40-count limit removes
  weaker events, which raises the average for small particles, and the 100 nm
  recording has a different intensity scale.
- **Particle diameter is not estimated.** The spot size is set by the optics, so
  the size of a region does not give the diameter.

## Synthetic benchmark

```bash
python -m sprmff benchmark -o output/benchmark --recordings 40 8 30 --steps 400
```

This generates labelled recordings, trains the networks, chooses every threshold on
validation recordings, and scores all methods on 30 separate test recordings. A
detection is correct if it lies within 5 px and 3 frames of a true event. Each true
event can be matched only once.

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Step-response detector | 0.597 | 0.486 | 0.536 |
| Random forest on pixel features | 0.618 | 0.781 | 0.690 |
| 3D fully convolutional network | 0.852 | 0.784 | 0.816 |
| 3D residual U-Net with attention | 0.896 | 0.806 | 0.848 |

The test set holds 278 events.

These numbers describe **synthetic data only**, with one random seed and a small
version of the U-Net (360,392 parameters; the full-size network is
`--base 32 --levels 5`). They are not an estimate of accuracy on real recordings, and
they are not the benchmark reported in the paper, which this repository does not
reproduce. The full record is in
[`results/synthetic_benchmark/benchmark.json`](results/synthetic_benchmark/benchmark.json).

One difference from the paper's description: the spatial attention compares each
voxel with a pooled set of at most 256 positions. Comparing every voxel with every
other one would take about 17 GB for a single 16 x 64 x 64 patch.

## Tests

```bash
pytest
ruff check .
```

## Repository layout

```
sprmff/        package: loading, preprocessing, detection, network, benchmark, reports
tests/         automated tests on small generated data
data/          description of the recordings (no raw data)
results/       tables and figures from the runs shown above
```

## Policies

[License (MIT)](LICENSE) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) ·
[Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) ·
[Data and privacy](PRIVACY.md)
