# ⚽ AI Referee Decision System

A complete deep learning pipeline for football (soccer) video analysis using **YOLOv8**, **ByteTrack**, and **Streamlit**.

> **College-level deep learning project** — beginner-friendly, well-documented, and fully functional.

---

## 🗂️ Project Structure

```
ai_referee/
├── app.py                      ← Streamlit web interface (run this for the UI)
├── run.py                      ← Command-line interface
├── requirements.txt            ← Python dependencies
│
├── src/                        ← Core Python modules
│   ├── detector.py             ← YOLOv8 object detection wrapper
│   ├── tracker.py              ← ByteTrack multi-object tracking
│   ├── decision_engine.py      ← Rule-based referee logic (GOAL / OUT)
│   ├── visualizer.py           ← OpenCV frame annotation & overlays
│   └── pipeline.py             ← Main orchestrator tying everything together
│
├── config/
│   ├── settings.yaml           ← System configuration (edit field boundaries here)
│   └── dataset.yaml            ← YOLOv8 training dataset config
│
├── notebooks/
│   └── train_yolov8.py         ← Google Colab training guide
│
├── models/                     ← Put your trained best.pt here
├── data/                       ← Dataset storage
└── outputs/videos/             ← Processed videos saved here
```

---

## 🚀 Quick Start (5 minutes)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Test with the pretrained YOLOv8 model (no training needed!)
```bash
# Edit config/settings.yaml → change model.weights to "yolov8n.pt"
# Also set your video's goal line positions in the field section

python run.py --input your_match.mp4 --model yolov8n.pt --max_frames 300
```

### 3. Launch the web interface
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🏋️ Training Your Own Model

### Recommended Datasets

| Dataset | Source | Classes | Notes |
|---------|--------|---------|-------|
| **DFL Football Detection** | [Roboflow Universe](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) | ball, player | 663 images, great starting point |
| **Football Player Detection** | [Roboflow](https://universe.roboflow.com/new-workspace-kvgxo/football-player-detection-jhs3v) | ball, player, referee, goalkeeper | 4 classes |
| **SoccerNet** | [soccernet.ecv.net](https://www.soccer-net.org/) | Multiple | Large-scale, for research |
| **Your own footage** | Record + Roboflow annotate | Custom | Best for your specific camera angle |

### Training in Google Colab (Free GPU!)

1. Open `notebooks/train_yolov8.py` 
2. Copy each section into a new Colab cell
3. Enable GPU: **Runtime → Change runtime type → T4 GPU**
4. Follow the step-by-step instructions

Expected results after 50 epochs:
- **mAP50 > 0.75** = Good
- **mAP50 > 0.85** = Excellent
- Training time: ~30-60 min on T4

### Training from command line (local GPU)
```bash
yolo detect train \
  data=config/dataset.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=640 \
  batch=16 \
  project=runs \
  name=football_referee
```

---

## 📐 Setting Up Field Boundaries

The decision engine needs to know where the goal lines are in **pixel coordinates**.

1. Open your video in VLC or any player
2. Pause at a frame with the full pitch visible
3. Take a screenshot
4. Open in an image editor (Paint, GIMP, etc.)
5. Hover over the goal line posts and note the X,Y pixel positions
6. Edit `config/settings.yaml`:

```yaml
field:
  width_px: 1280        # Your video width
  height_px: 720        # Your video height
  left_goal_x: 95       # X-position of left goal line
  right_goal_x: 1185    # X-position of right goal line
  goal_top_y: 290       # Y-position of top of goal
  goal_bottom_y: 430    # Y-position of bottom of goal
```

---

## ⚙️ Configuration Reference

Edit `config/settings.yaml` to customize behavior:

| Setting | Default | Description |
|---------|---------|-------------|
| `model.confidence_threshold` | 0.45 | Min confidence to accept detection |
| `decisions.goal_confirmation_frames` | 5 | Frames ball must be in goal to confirm GOAL |
| `decisions.out_confirmation_frames` | 3 | Frames ball must be out to confirm OUT |
| `output.track_trail_length` | 25 | How many past ball positions to show |

---

## 🔬 How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                    Processing Pipeline                          │
│                                                                 │
│  Video ──► Frame ──► YOLOv8 ──► ByteTrack ──► Decision Engine  │
│   File     Extract   Detect     Track IDs     GOAL / OUT       │
│                         │           │               │           │
│                     Bboxes +    Consistent     Rule-Based       │
│                     Conf Score  Track IDs      Logic            │
│                                     │               │           │
│                             Visualizer ◄────────────┘          │
│                             (Draw everything)                   │
│                                     │                           │
│                              Output Video ◄── Annotated frames  │
└─────────────────────────────────────────────────────────────────┘
```

### Decision Logic

```python
# GOAL: Ball crosses goal line AND is within goal height
if ball.x < left_goal_x AND goal_top_y < ball.y < goal_bottom_y:
    → GOAL (Left) after 5 consecutive frames

# OUT: Ball leaves field boundary  
if ball.x < field_margin AND not near_goal:
    → OUT (Left) after 3 consecutive frames
```

---

## 🌐 Deployment

### Option 1: Streamlit Cloud (Easiest)
1. Push your code to GitHub (include `models/best.pt`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file: `app.py`
5. Deploy!

### Option 2: Docker
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501"]
```

### Option 3: Hugging Face Spaces
Upload your code and model to a Hugging Face Space with Streamlit SDK.

---

## 📊 Expected Performance

| Hardware | Processing Speed |
|----------|-----------------|
| NVIDIA T4 (Colab) | ~45-60 fps |
| NVIDIA RTX 3060 | ~80-120 fps |
| Apple M2 (MPS) | ~30-50 fps |
| CPU only (i7) | ~8-15 fps |

For real-time analysis, use `yolov8n` (nano) for speed. For accuracy, use `yolov8m` (medium).

---

## 🐛 Troubleshooting

**"No module named 'ultralytics'"**
```bash
pip install ultralytics supervision
```

**"CUDA out of memory"**
- Reduce `batch` size in training: `batch=8` or `batch=4`
- Use `yolov8n` (smallest model)

**Ball not detected well**
- Lower `confidence_threshold` to 0.35
- Make sure your training data has lots of ball annotations
- The ball is small — try `imgsz=1280` during training

**False GOAL detections**
- Increase `goal_confirmation_frames` to 8-10
- Double-check your `left_goal_x` and `right_goal_x` values

---

## 📚 Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- [Supervision Library](https://supervision.roboflow.com/)
- [Roboflow Universe](https://universe.roboflow.com/) — thousands of football datasets
- [SoccerNet](https://www.soccer-net.org/) — academic football dataset

---

*Built with ❤️ using YOLOv8, ByteTrack, OpenCV, and Streamlit*
