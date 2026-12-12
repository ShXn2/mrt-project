"""Detect, track and count people crossing a line in a video."""

import argparse
from datetime import datetime

import cv2
from dotenv import load_dotenv
from ultralytics import YOLO

from people_counter.counter import LineCounter
from people_counter.sinks import sinks_from_env

PERSON_CLASS = 0
GREEN, RED, BLUE = (0, 255, 0), (0, 0, 255), (255, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/IMG_3583.mp4", help="video file or camera index")
    parser.add_argument("--model", default="models/yolov8n.pt", help="YOLO weights")
    parser.add_argument("--line-y", type=int, default=760, help="y position of the counting line, in pixels")
    parser.add_argument("--no-display", action="store_true", help="run without a preview window")
    return parser.parse_args()


def draw_person(frame, box, track_id):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10), FONT, 0.6, GREEN, 2)


def draw_totals(frame, counter):
    cv2.line(frame, (0, counter.line_y), (frame.shape[1], counter.line_y), RED, 2)
    text = f"IN: {counter.count_in}  OUT: {counter.count_out}"
    cv2.putText(frame, text, (50, 50), FONT, 1.2, BLUE, 3)


def process_frame(frame, model, counter, sinks):
    """Track people in one frame, update the counts and draw the overlay."""
    boxes = model.track(frame, persist=True, classes=[PERSON_CLASS], verbose=False)[0].boxes
    if boxes.id is not None:
        for xyxy, track_id in zip(boxes.xyxy.int().tolist(), boxes.id.int().tolist()):
            center_y = (xyxy[1] + xyxy[3]) // 2
            direction = counter.update(track_id, center_y)
            if direction:
                for sink in sinks:
                    sink.send(direction, counter.total(direction), datetime.now())
            draw_person(frame, xyxy, track_id)
    draw_totals(frame, counter)


def main():
    args = parse_args()
    load_dotenv()

    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    model = YOLO(args.model)
    counter = LineCounter(line_y=args.line_y)
    sinks = sinks_from_env()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            process_frame(frame, model, counter, sinks)
            if not args.no_display:
                cv2.imshow("People Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        for sink in sinks:
            sink.close()

    print(f"IN: {counter.count_in}  OUT: {counter.count_out}")


if __name__ == "__main__":
    main()
