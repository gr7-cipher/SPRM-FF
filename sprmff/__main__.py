"""Command line: ``python -m sprmff {detect,benchmark} ...``"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from .config import PipelineConfig


def detect_command(args) -> None:
    from .detection import detect
    from .io import load_sequence
    from .preprocessing import noise_statistics, preprocess
    from .reporting import plot_detection_map, plot_kinetics, plot_traces, write_tables, write_video

    names = {f.name for f in fields(PipelineConfig)}
    settings = {k: v for k, v in vars(args).items() if k in names and v is not None}
    config = PipelineConfig(**settings)
    name = args.name or args.data.resolve().name
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.data}")
    stack = load_sequence(args.data, args.pattern, args.max_frames)
    print(f"{len(stack)} frames of {stack.shape[1]} x {stack.shape[2]} pixels; preprocessing")
    filtered, drift = preprocess(stack, config)
    noise = noise_statistics(stack, filtered, drift)
    print("detecting steps")
    events, traces, maps = detect(filtered, config)
    summary = write_tables(name, events, noise, len(stack), config, args.output)
    if not args.no_figures:
        plot_detection_map(name, stack, maps, events, config, args.output)
        plot_kinetics(name, events, len(stack), config, args.output)
        plot_traces(name, events, traces, args.output)
    if args.video:
        write_video(stack, filtered, events, config, args.output / "detections.mp4")
    print(
        f"{name}: {summary['events']} events, {summary['high_confidence']} with high confidence, "
        f"field SNR {noise['snr_db']:.2f} dB; results in {args.output}"
    )


def benchmark_command(args) -> None:
    import torch

    from .evaluation import run_benchmark

    report, model = run_benchmark(
        recordings=tuple(args.recordings), steps=args.steps, base=args.base,
        levels=args.levels, seed=args.seed, device=args.device,
    )  # fmt: skip
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {"state_dict": model.cpu().state_dict(), "base": args.base, "levels": args.levels},
        args.output / "res_unet_3d.pt",
    )
    print(f"results in {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sprmff", description=__doc__)
    commands = parser.add_subparsers(required=True)

    d = commands.add_parser("detect", help="detect binding events in a TIFF sequence")
    d.add_argument("data", type=Path, help="folder with one TIFF file per frame")
    d.add_argument("-o", "--output", type=Path, required=True)
    d.add_argument("--name", help="dataset name used in the reports (default: folder name)")
    d.add_argument("--pattern", default="*.tif*")
    d.add_argument("--max-frames", type=int)
    d.add_argument("--no-figures", action="store_true")
    d.add_argument("--video", action="store_true", help="also write detections.mp4 (large)")
    d.add_argument("--step-window", type=int)
    d.add_argument("--z-threshold", type=float)
    d.add_argument("--min-step-height", type=float, help="in camera counts")
    d.add_argument("--min-step-quality", type=float, help="drop events with a weaker step")
    d.add_argument("--merge-distance-px", type=float,
                   help="count events this close, binding together, as one particle")  # fmt: skip
    d.set_defaults(run=detect_command)

    b = commands.add_parser("benchmark", help="train and compare detectors on synthetic data")
    b.add_argument("-o", "--output", type=Path, required=True)
    b.add_argument("--recordings", type=int, nargs=3, default=(40, 10, 30),
                   metavar=("TRAIN", "VAL", "TEST"))  # fmt: skip
    b.add_argument("--steps", type=int, default=600)
    b.add_argument("--base", type=int, default=8, help="U-Net base width (paper: 32)")
    b.add_argument("--levels", type=int, default=4, help="U-Net levels (paper: 5)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--device", default="auto")
    b.set_defaults(run=benchmark_command)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
