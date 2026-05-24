# CCTV Crowd Monitoring Prototype

A lightweight **video human tracking and behavior analysis prototype based on YOLOv8**.

This project analyzes pedestrian movement in a video feed and turns raw footage into useful behavior insights such as:

- How many people are visible right now?
- Which people stayed unusually long?
- Which people appear slow-moving or stationary?
- When did a person first appear?
- Where did a person move throughout the scene?
- How long did a person stay in the monitored area?
- Which areas attract more pedestrian activity over time?

The goal is to turn a video feed into **human behavior insights that may support security, crowd monitoring, and business analysis**.

---

# Example Use Scenarios

## Security Monitoring

A surveillance operator monitors a public area.

The system can help identify:

- Long-dwell subjects
- Slow-moving subjects
- Potential loitering behavior
- Replay and tracking of a selected subject

---


## Street Business / Marketplace Analysis

A fixed street camera monitors a commercial district, shopping street, or market.

The system can help estimate:

- Which shops attract the most pedestrian traffic
- How many people enter / leave a storefront zone
- Which storefronts have higher dwell activity
- Peak shopping hours
- Areas where people slow down or gather


---


# System Requirements

## Recommended Hardware

- NVIDIA GPU (CUDA supported)
- 8GB+ VRAM minimum
- 16GB+ RAM recommended

Tested on:

```text
RTX 5090
32GB VRAM
```

---

## Software

- Python 3.11
- CUDA-enabled PyTorch
- FFmpeg 

---

# Deployment / Installation

## 1. Create virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. YOLO model

YOLO will automatically download on first run:

```text
yolov8m.pt
```

---

## 4. Run backend

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

---

## 5. Open browser

```text
http://127.0.0.1:8001
```

---

# Project Features

## 1. Human Detection

Uses **YOLOv8** to detect pedestrians in video frames.

Tracks:

- Bounding boxes
- Confidence scores
- Frame-level person presence

---

## 2. Multi-Object Tracking

Uses **ByteTrack** to assign persistent IDs across frames.

Provides:

- Person ID
- Position history
- Entry / exit timing
- Movement path

---

## 3. Dwell-Time Analytics

System automatically identifies:

### Long Dwell

People remaining visible longer than threshold.

Default:

```text
5 seconds
```

---

### Slow-Moving

People moving unusually slowly or remaining in one area.

---

### Combined Alert

People satisfying both:

```text
long dwell / slow
```

---

## 4. Scene Description

Generates timestamp-level summaries such as:

```text
Moderate pedestrian activity. 18 people visible.
Activity concentrated in bottom-center area.
2 people marked as long-dwell or slow-moving.
```

---

## 5. Structured Analytics Export

JSON report includes:

- Summary metrics
- Person-level analytics
- Event logs
- Timeline data
- Frame-level tracking results

---

# Frontend Walkthrough

The frontend is designed as a **security-monitoring style dashboard**.

---

## Video Monitor

Main panel displays:

- Raw uploaded video
- Dynamic tracking boxes
- Person IDs
- Dwell-time labels
- Status overlays

---

## Live Dashboard

Displays:

- Current visible people
- Peak visible people
- Unique tracked people
- Alert people
- Scene description
- Event timeline

---

## Trackable People Table

Displays all tracked people with:

- Person ID
- Visible duration
- Status
- Main zone
- Movement path

Supports filtering:

- All
- Long Dwell
- Slow-moving
- Normal

Supports sorting:

- First appearance
- Longest duration
- Shortest duration
- ID ascending
- Status severity

---

## Selected Person Detail Panel

When a user selects a person:

System displays:

- Person ID
- Visible duration
- Status
- Main zone
- Movement path
- First seen
- Last seen
- Total movement
- Average speed

---

# Frontend Buttons / Controls

## Upload Video

Upload CCTV-style video for analysis.

---

## Dwell Threshold

Adjust alert threshold.

Example:

```text
5 seconds
```

---

## Run Analysis

Starts:

- Detection
- Tracking
- Analytics generation
- Report generation

---

## Filter Buttons

Filter tracked people:

- All
- Long Dwell
- Slow-moving
- Normal

---

## Sort Dropdown

Sort people by:

- First appearance
- Longest duration
- Shortest duration
- ID
- Status severity

---

## Track Button

When a person is selected:

- Video jumps to first appearance
- Video pauses
- Only selected person remains highlighted
- User can replay that person’s movement

---

## Clear Tracking

Returns to overview mode.

---

## Download JSON Report

Exports structured analytics.

---

# How to Use

## Step 1

Upload video.

---

## Step 2

Set dwell threshold.

---

## Step 3

Click:

```text
Run Analysis
```

---

## Step 4

Review:

- Live dashboard
- Event alerts
- People table
- Scene summary

---

## Step 5

Select a person and click:

```text
Track
```

System will:

- Jump to first appearance
- Pause
- Highlight only that subject

---

## Step 6

Download JSON report if needed.

---

# Next Steps / Future Improvements

Since this is a prototype, there is room for further improvement.

---

## Perspective-Aware Detection

Current detection performs better when pedestrians are closer to the camera.

Future improvements may include:

- Region crop + resize inference
- Perspective-aware tiled detection
- Region-specific detection passes
- Camera-depth adaptive confidence tuning

This would improve detection in:

- Far-field pedestrian regions
- Small-object crowded scenes
- Upper-frame compressed areas

---

## Storefront / Business Zone Analytics

Future versions could allow users to define:

- Shop entrance zones
- Storefront boundaries
- Commercial activity areas

This would allow:

- Entry / exit counting
- Store-level footfall comparison
- Dwell activity comparison
- Customer interest estimation

---

## Trajectory Heatmaps

Visualize:

- Walking flow
- Common paths
- Dwell hotspots
- Crowd congestion

---

## Dense Crowd Analytics

In highly crowded scenes:

Future versions could add:

- Crowd density estimation
- Zone occupancy analytics
- Flow estimation
- Heatmaps

---

## Zone-Based Alerts

Potential future support:

- Restricted area alerts
- Congestion alerts
- Time-based zone rules
- Entry / exit monitoring

---

## Cross-Camera Tracking

Potential future support:

- Re-entry detection
- Multi-camera person tracking
- Cross-camera ID matching

---

## Advanced Scene Understanding

Current scene descriptions are rule-based.

Future versions could integrate:

- Vision-language models
- Event summarization
- Scene reasoning
- Behavioral anomaly explanation

---

