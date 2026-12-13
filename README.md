# MRT People Counter

Counts people crossing a line in station video. YOLOv8 detects and tracks each person, the counts are stored in MySQL, and live totals go out over MQTT to a Node-RED dashboard.

```
video ──> YOLOv8 tracking ──> line crossing ──┬──> MySQL (history)
                                              └──> MQTT  (live totals for Node-RED)
```

## How it counts

Each person keeps a track ID between frames. When the centre of their box moves down across the line they count as **IN**, and when it moves up they count as **OUT**. A track counts at most once per direction, so standing near the line does not inflate the total.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m people_counter.app --source path/to/video.mp4
```

The station videos used in development are not included, to protect the privacy of the people in them.

Press `q` to stop. Options:

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Camera index, or the path to a video file |
| `--line-y` | `760` | Height of the counting line, in pixels |
| `--model` | `models/yolov8n.pt` | YOLO weights |
| `--no-display` | off | Run without the preview window |

## Save and publish counts

MySQL and MQTT are both optional. To turn them on, create the table with `schema.sql`, copy `.env.example` to `.env` and fill in the hosts.

| Output | Content |
|---|---|
| MySQL `people_log` | direction, running total, timestamp |
| MQTT `people/in`, `people/out` | running total |

## Structure

```
people_counter/
  app.py       video loop, detection and drawing
  counter.py   line-crossing logic
  sinks.py     MySQL and MQTT outputs
tests/         unit tests for the counting logic
data/          an example log
models/        YOLOv8n weights
```

Run the tests with `pip install pytest && python -m pytest`.

## Limitations

- The line position is set by hand for each camera angle.
- If tracking loses someone and gives them a new ID, they can be counted again or missed.
- Accuracy has not been measured against a manual count.
