<div align="center">

# 🦺 SafeYouth AI

**A smart safety gate that checks for a helmet and a safety vest before an engineer enters a construction site**

YOLOv8 · OpenCV · ByteTrack · Streamlit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saraalnairat22-dev/SafeYouth-AI/blob/main/SafeYouth_Safety_Gate.ipynb)

<img src="assets/dashboard.png" alt="SafeYouth AI dashboard" width="850">

</div>

## How it works

1. YOLOv8 detects `person`, `helmet`, `no-helmet`, `vest` and `no-vest`.
2. Each helmet or vest is assigned to the person whose box contains its centre.
3. Each person gets a decision:

| Detected | Decision |
|---|---|
| Helmet and vest | ✅ **Allowed** |
| `no-helmet` or `no-vest` | ⛔ **Denied** |
| Anything else | 🟡 **Recheck** by a human |

<div align="center"><img src="assets/safety_gate.png" alt="Safety gate decisions on a test image" width="520"></div>

## Results

Test set (90 unseen images), fine-tuned YOLOv8s:

| Class | Precision | Recall | mAP@0.5 |
|---|---:|---:|---:|
| helmet | 81.0% | 84.6% | 86.4% |
| no-helmet | 83.9% | 41.7% | 59.7% |
| no-vest | 58.2% | 75.4% | 66.1% |
| person | 85.2% | 87.9% | 87.1% |
| vest | 83.7% | 67.4% | 80.4% |
| **All** | **78.4%** | **71.4%** | **75.9%** |

On the validation set, YOLOv8s reached 86.2% mAP@0.5 against 82.3% for the YOLOv8n baseline.

### Loss curves
<img src="assets/loss_curves.png" alt="Training and validation loss curves" width="900">

### Confusion matrix
<img src="assets/confusion_matrix.png" alt="Normalised confusion matrix" width="600">

## Run the dashboard

You need Python, `ffmpeg`, and the trained weights (`best.pt`, from `Results_Final/improved/weights/` after running the notebook).

```bash
git clone https://github.com/saraalnairat22-dev/SafeYouth-AI.git
cd SafeYouth-AI/Dashboard
# put best.pt in this folder
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── SafeYouth_Safety_Gate.ipynb        # final pipeline: training, evaluation, safety gate
├── SafeYouth_Data_Preparation.ipynb   # early exploration
├── Dashboard/                         # Streamlit app
└── assets/                            # figures used in this README
```

## Limitations

- Recall on `no-helmet` is low (41.7%), so the system should assist a safety officer, not replace one.
- The dataset is small, largely grayscale, and not captured at a real site gate.

## Dataset

[Construction Safety v1, Roboflow Universe](https://universe.roboflow.com/my-ppe-detection/construction-safety-gsnvb-zkjfo/dataset/1), licensed under CC BY 4.0.

## Author

**Sara Alnairat**, Computer Vision (0135326), Al-Zaytoonah University of Jordan. Supervised by Dr. Akram Fatayer.

---

<div align="center"><img src="Dashboard/banner.png" alt="SafeYouth AI: AI-powered PPE detection and workplace safety monitoring" width="100%"></div>
