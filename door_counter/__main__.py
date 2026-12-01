"""Run the doorway counter on a video and save an annotated copy.

Example:
    python -m door_counter --source assets/people-crossing.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from door_counter.engine import DoorCounter, DoorSettings, fit_frame
from door_counter.sources import ensure_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Count people entering and leaving through a doorway line.")
    parser.add_argument("--source", default="sample", help="Video path, or 'sample' for the bundled clip.")
    parser.add_argument("--output", default="runs/counted.mp4", help="Annotated video path.")
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--position", type=float, default=0.50)
    parser.add_argument("--orientation", choices=("horizontal", "vertical"), default="horizontal")
    parser.add_argument("--inside", choices=("below", "above", "left", "right"), default="below")
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    source = ensure_sample() if args.source == "sample" else Path(args.source)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    counter = DoorCounter()
    settings = DoorSettings(
        orientation=args.orientation,
        position=args.position,
        inside=args.inside,
        confidence=args.confidence,
        model_name=args.model,
    )
    preview = output.with_name("preview.jpg")
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = fit_frame(frame)
            result = counter.process(frame, settings)
            frames += 1
            if writer is None:
                height, width = result.image.shape[:2]
                writer = cv2.VideoWriter(
                    str(output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
            writer.write(result.image)
            if frames % 15 == 0:
                cv2.imwrite(str(preview), result.image)
                print(
                    f"frame {frames}  in={result.entered}  out={result.exited}  "
                    f"inside={result.inside}  visible={result.visible}  fps={result.fps:.1f}",
                    flush=True,
                )
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        counter.close()

    if frames:
        cv2.imwrite(str(preview), result.image)
    print(
        f"done frames={frames} in={counter.counter.entered} out={counter.counter.exited} "
        f"video={output}"
    )


if __name__ == "__main__":
    main()
