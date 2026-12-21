"""Portable commands: python -m match_analysis analyze/evaluate/verify-evaluation/freeze/export-viewer."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Experimental offline broadcast football analysis"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    analysis = subs.add_parser("analyze")
    for name in ("video", "checkpoint", "output"):
        analysis.add_argument("--" + name, required=True, type=Path)
    for name in ("config", "metadata", "pitch-root"):
        analysis.add_argument("--" + name, type=Path)
    analysis.add_argument(
        "--ball-checkpoint",
        type=Path,
        help="Optional four-class adaptation checkpoint for ball detections only",
    )
    analysis.add_argument("--device", default="cpu", help="cpu, mps or CUDA device 0")
    analysis.add_argument("--resume", action="store_true")
    analysis.add_argument("--max-seconds", type=float)
    for command, target in (("evaluate", "output"), ("verify-evaluation", "report")):
        evaluation = subs.add_parser(command)
        for name in ("run", "annotations", "partition", target):
            evaluation.add_argument("--" + name, required=True, type=Path)
    freeze = subs.add_parser("freeze")
    freeze.add_argument("--sources", required=True, type=Path)
    freeze.add_argument("--output", required=True, type=Path)
    control = subs.add_parser(
        "recompute-control",
        help="Automatically recompute team control from completed observed tracks; CPU only",
    )
    control.add_argument("--run", required=True, type=Path)
    control.add_argument("--output", required=True, type=Path)
    control.add_argument(
        "--refresh-airborne",
        action="store_true",
        help="Recompute upper-body-overlap uncertainty from recorded pixel boxes",
    )
    control.add_argument(
        "--propagate-teams",
        action="store_true",
        help="Give unassigned player rows the team their track shows in the rest of the run (at least 5 assigned observations, 80% agreeing)",
    )
    viewer = subs.add_parser(
        "export-viewer",
        help="Export a finished run as a static web viewer (analysis.json + clip.mp4); CPU only",
    )
    viewer.add_argument("--run", required=True, type=Path)
    viewer.add_argument("--output", required=True, type=Path)
    viewer.add_argument("--video", type=Path, help="Defaults to the run's recorded video")
    viewer.add_argument(
        "--no-transcode",
        action="store_true",
        help="Copy the video unchanged (it must already be browser-playable H.264)",
    )
    viewer.add_argument("--max-height", type=int, default=720)
    viewer.add_argument(
        "--model-report",
        type=Path,
        help="Selection report (*-selection.json) of the detector checkpoint, shown on the page as a model card",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                str(args.output.resolve().parent / "ultralytics-config"),
            )
            Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_AUTOINSTALL", "false")
            from .config import Config
            from .pipeline import analyze

            result = analyze(
                args.video,
                args.checkpoint,
                args.output,
                Config.load(args.config),
                json.loads(args.metadata.read_text()) if args.metadata else None,
                args.pitch_root,
                args.device,
                args.resume,
                args.max_seconds,
                ball_checkpoint=args.ball_checkpoint,
            )
        elif args.command == "recompute-control":
            from .control import recompute

            result = recompute(
                args.run, args.output, args.refresh_airborne, args.propagate_teams
            )
        elif args.command == "export-viewer":
            from .viewer import export_viewer

            result = export_viewer(
                args.run,
                args.output,
                args.video,
                not args.no_transcode,
                args.max_height,
                args.model_report,
            )
        elif args.command == "freeze":
            from .evaluation import freeze

            result = freeze(args.sources, args.output)
        elif args.command == "verify-evaluation":
            from .evaluation import verify_evaluation

            result = verify_evaluation(args.run, args.annotations, args.partition, args.report)
        else:
            from .evaluation import evaluate

            result = evaluate(args.run, args.annotations, args.partition, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
