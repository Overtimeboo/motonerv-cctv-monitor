import json, math, shutil, subprocess, time
from collections import defaultdict
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEBUG = True
MODEL_PATH = "yolov8x.pt"
CONF_THRESHOLD = 0.12
FULL_FRAME_IMGSZ = 2560

DWELL_ALERT_SECONDS = 5.0
SLOW_MOVEMENT_PIXELS_PER_SECOND = 25.0


def log(msg):
    if DEBUG:
        print(f"[CCTV DEBUG] {msg}", flush=True)


def format_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def get_zone(x, y, width, height):
    col = "left" if x < width / 3 else "center" if x < 2 * width / 3 else "right"
    row = "top" if y < height / 3 else "middle" if y < 2 * height / 3 else "bottom"
    return f"{row}-{col}"


def classify_status(dwell, speed, dwell_threshold):
    if dwell >= dwell_threshold and speed < SLOW_MOVEMENT_PIXELS_PER_SECOND:
        return "long dwell / slow"
    if dwell >= dwell_threshold:
        return "long dwell"
    if dwell >= 2 and speed < SLOW_MOVEMENT_PIXELS_PER_SECOND:
        return "slow-moving"
    return "normal"


def convert_to_browser_mp4(input_path: Path, output_path: Path):
    if shutil.which("ffmpeg") is None:
        shutil.copy(input_path, output_path)
        return

    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def scene_description(count, alert_count, busiest_zone):
    if count >= 25:
        level = "High pedestrian activity"
    elif count >= 12:
        level = "Moderate pedestrian activity"
    elif count > 0:
        level = "Low pedestrian activity"
    else:
        level = "No trackable pedestrians visible"

    desc = f"{level}. {count} trackable pedestrians are visible."
    if busiest_zone:
        desc += f" Activity is concentrated around the {busiest_zone} area."
    if alert_count > 0:
        desc += f" {alert_count} person(s) are marked as long-dwell or slow-moving."
    return desc


def analyze_video(video_path: str, job_id: str, dwell_threshold: float = DWELL_ALERT_SECONDS):
    start = time.time()
    video_path = Path(video_path)

    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    raw_copy_path = job_dir / "source_raw.mp4"
    source_video_path = job_dir / "source.mp4"
    report_path = job_dir / "report.json"

    log(f"Starting analysis job_id={job_id}")
    log(f"Model={MODEL_PATH}, imgsz={FULL_FRAME_IMGSZ}, conf={CONF_THRESHOLD}")

    shutil.copy(video_path, raw_copy_path)
    convert_to_browser_mp4(raw_copy_path, source_video_path)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    log(f"Video: {width}x{height}, fps={fps:.2f}, frames={total_frames}")

    model = YOLO(MODEL_PATH)
    log("YOLO loaded. Starting tracking stream...")

    people = defaultdict(lambda: {
        "id": None,
        "first_seen_frame": None,
        "last_seen_frame": None,
        "positions": [],
        "zones": [],
        "total_distance": 0.0,
    })

    frame_records = []
    timeline = []
    events = []
    peak_count = 0
    previous_count = 0
    last_peak = 0

    results_stream = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONF_THRESHOLD,
        iou=0.45,
        classes=[0],
        device=0,
        imgsz=FULL_FRAME_IMGSZ,
        max_det=500,
        verbose=False,
    )

    for frame_index, result in enumerate(results_stream):
        frame_start = time.time()
        timestamp = frame_index / fps
        current_people = []
        current_ids = set()
        zone_counts = defaultdict(int)
        alert_count = 0

        boxes = result.boxes

        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            for box, track_id, conf in zip(xyxy, track_ids, confs):
                x1, y1, x2, y2 = map(float, box)
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                current_ids.add(track_id)

                p = people[track_id]
                p["id"] = int(track_id)

                if p["first_seen_frame"] is None:
                    p["first_seen_frame"] = frame_index

                if p["positions"]:
                    p["total_distance"] += distance(p["positions"][-1], (cx, cy))

                p["last_seen_frame"] = frame_index
                p["positions"].append((cx, cy))

                zone = get_zone(cx, cy, width, height)
                p["zones"].append(zone)
                zone_counts[zone] += 1

                dwell = (frame_index - p["first_seen_frame"]) / fps
                speed = p["total_distance"] / max(dwell, 0.1)
                status = classify_status(dwell, speed, dwell_threshold)

                if status != "normal":
                    alert_count += 1

                current_people.append({
                    "id": int(track_id),
                    "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "confidence": round(float(conf), 3),
                    "dwell": round(dwell, 2),
                    "speed": round(speed, 2),
                    "status": status,
                    "zone": zone,
                })

        count = len(current_people)
        peak_count = max(peak_count, count)
        busiest_zone = max(zone_counts, key=zone_counts.get) if zone_counts else None

        frame_records.append({
            "frame": frame_index,
            "time": round(timestamp, 2),
            "count": count,
            "alert_count": alert_count,
            "busiest_zone": busiest_zone,
            "description": scene_description(count, alert_count, busiest_zone),
            "people": current_people,
        })

        if frame_index % max(1, int(fps)) == 0:
            timeline.append({
                "time": round(timestamp, 2),
                "count": count,
                "alert_count": alert_count,
                "active_ids": sorted([int(x) for x in current_ids]),
                "description": scene_description(count, alert_count, busiest_zone),
            })

        if count > previous_count + 3:
            events.append({
                "time": format_time(timestamp),
                "type": "crowd increase",
                "message": f"Trackable pedestrian count increased to {count}.",
            })

        if peak_count > last_peak:
            last_peak = peak_count
            events.append({
                "time": format_time(timestamp),
                "type": "peak count",
                "message": f"New peak trackable pedestrian count: {peak_count}.",
            })

        previous_count = count

        if frame_index % 30 == 0 or frame_index == total_frames - 1:
            elapsed = time.time() - start
            pct = (frame_index + 1) / max(total_frames, 1) * 100
            log(
                f"Frame {frame_index + 1}/{total_frames} ({pct:.1f}%) | "
                f"count={count}, alerts={alert_count}, elapsed={elapsed:.1f}s, "
                f"frame_time={time.time() - frame_start:.2f}s"
            )

    people_summary = []
    alert_people = []

    for track_id, p in people.items():
        if p["first_seen_frame"] is None:
            continue

        first = p["first_seen_frame"] / fps
        last = p["last_seen_frame"] / fps
        duration = max(0, last - first)
        speed = p["total_distance"] / max(duration, 0.1)
        status = classify_status(duration, speed, dwell_threshold)
        main_zone = max(set(p["zones"]), key=p["zones"].count) if p["zones"] else "unknown"
        path = f"{p['zones'][0]} → {p['zones'][-1]}" if p["zones"] else "unknown"

        summary = {
            "id": int(track_id),
            "first_seen_seconds": round(first, 2),
            "last_seen_seconds": round(last, 2),
            "first_seen": format_time(first),
            "last_seen": format_time(last),
            "visible_duration": round(duration, 2),
            "total_movement_pixels": round(p["total_distance"], 2),
            "avg_speed_pixels_per_second": round(speed, 2),
            "status": status,
            "main_zone": main_zone,
            "path": path,
        }

        people_summary.append(summary)

        if status != "normal":
            alert_people.append(summary)
            events.append({
                "time": summary["last_seen"],
                "type": "person alert",
                "message": f"Person #{track_id} marked as {status} in {main_zone}.",
            })

    people_summary.sort(key=lambda x: x["visible_duration"], reverse=True)
    alert_people.sort(key=lambda x: x["visible_duration"], reverse=True)

    avg_dwell = (
        sum(p["visible_duration"] for p in people_summary) / len(people_summary)
        if people_summary else 0
    )

    report = {
        "job_id": job_id,
        "video_name": video_path.name,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "duration_seconds": round(total_frames / fps, 2),
        "definitions": {
            "normal": "Tracked person below the dwell threshold and not unusually slow.",
            "long_dwell": f"Tracked person visible for at least {dwell_threshold} seconds.",
            "slow_moving": f"Tracked person visible for at least 2 seconds with average screen-space speed below {SLOW_MOVEMENT_PIXELS_PER_SECOND} px/s.",
            "long_dwell_slow": "Tracked person satisfying both long-dwell and slow-moving rules.",
            "note": "Only stable, trackable pedestrians are used for person-level analytics. Far-field dense pedestrians are documented as a limitation rather than overclaimed.",
        },
        "summary": {
            "unique_people_tracked": len(people_summary),
            "peak_trackable_people": peak_count,
            "average_visible_duration": round(avg_dwell, 2),
            "longest_visible_duration": people_summary[0]["visible_duration"] if people_summary else 0,
            "alert_people_count": len(alert_people),
            "dwell_threshold_seconds": dwell_threshold,
            "slow_speed_threshold_pixels_per_second": SLOW_MOVEMENT_PIXELS_PER_SECOND,
        },
        "people": people_summary,
        "alerts": alert_people[:50],
        "events": events[:100],
        "timeline": timeline,
        "frames": frame_records,
        "source_video": f"/outputs/{job_id}/source.mp4",
        "report_url": f"/outputs/{job_id}/report.json",
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    log(f"Report saved: {report_path}")
    log(f"Finished in {time.time() - start:.1f}s")
    return report