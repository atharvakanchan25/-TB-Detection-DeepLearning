# TB Detection AI — Professional Project

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](#)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange)](#)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green)](#)
[![Research](https://img.shields.io/badge/Purpose-Research%20Only-red)](#)

> **⚠️ Research Disclaimer:** This system is for research and educational purposes only.
> It is **not** a medical device and must not be used for clinical diagnosis.
> Always consult a qualified healthcare professional.

---

## Project Structure

```
TB-Detection/
├── app/                        # Flask web application
│   ├── __init__.py             # App factory
│   ├── routes.py               # URL routes & API endpoint
│   ├── predictor.py            # Model loading, inference, visualisation
│   ├── static/
│   │   ├── css/style.css       # Dark-theme UI
│   │   └── js/app.js           # Drag-drop upload, preview
│   └── templates/
│       ├── base.html           # Shared layout
│       ├── index.html          # Landing page
│       ├── analyze.html        # Upload page
│       ├── results.html        # Results page
│       └── about.html          # About page
├── models/                     # Place trained .h5 files here
│   ├── unet_model_best.h5      ← download from Kaggle
│   └── densenet_model_best.h5  ← download from Kaggle
├── training/
│   └── train_kaggle.py         # Full training script (run on Kaggle GPU)
├── run.py                      # Entry point
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone / copy the project
cd TB-Detection

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place trained models in models/
#    unet_model_best.h5
#    densenet_model_best.h5

# 5. Run
python run.py
# Open http://localhost:5000
```

---

## Training (Kaggle GPU)

1. Go to [kaggle.com](https://kaggle.com) → New Notebook → Script mode
2. Add datasets:
   - `chest-x-ray-lungs-segmentation`
   - `tuberculosis-tb-chest-xray-dataset`
3. Upload `training/train_kaggle.py` and run
4. Download `unet_model_best.h5` and `densenet_model_best.h5` from `/kaggle/working/`
5. Place both files in `TB-Detection/models/`

---

## Architecture

| Stage | Model | Input | Purpose |
|-------|-------|-------|---------|
| 1 | U-Net | 256×256×3 | Lung segmentation |
| 2 | DenseNet121 | 224×224×3 | TB classification |

**Training fixes applied:**
- `label=0` → Normal, `label=1` → TB (verified)
- `compute_class_weight('balanced')` for 5:1 imbalance
- Last 30 DenseNet layers unfrozen for fine-tuning
- 5-fold cross-validation + EarlyStopping + ReduceLROnPlateau

---

## API

```
POST /api/predict
Content-Type: multipart/form-data
Body: file=<image>

Response:
{
  "prediction": "Normal" | "TB Detected",
  "tb_probability": 0.12,
  "normal_probability": 0.88,
  "confidence": 0.76,
  "risk_level": "Low" | "Medium" | "High"
}
```

---

## Contact

**Atharva Kanchan**  
athatvakanchan959@gmail.com  
[github.com/atharvakanchan25](https://github.com/atharvakanchan25)
