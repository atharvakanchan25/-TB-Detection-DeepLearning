import os
import io
import base64
import logging
import traceback
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

log = logging.getLogger(__name__)

# ── Model state ──────────────────────────────────────────────────────────────
_seg_model = None
_cls_model = None

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def load_models():
    global _seg_model, _cls_model
    seg_path = os.path.join(MODELS_DIR, 'unet_model_best.h5')
    cls_path = os.path.join(MODELS_DIR, 'densenet_model_best.h5')
    log.info('Loading models from: %s', os.path.abspath(MODELS_DIR))

    try:
        log.debug('Loading U-Net from %s', seg_path)
        _seg_model = tf.keras.models.load_model(seg_path)
        log.info('U-Net loaded  — input shape: %s', _seg_model.input_shape)

        log.debug('Loading DenseNet from %s', cls_path)
        _cls_model = tf.keras.models.load_model(cls_path)
        log.info('DenseNet loaded — input shape: %s', _cls_model.input_shape)

        log.info('All models loaded successfully.')
    except Exception as exc:
        log.error('Model load failed: %s', exc, exc_info=True)
        _seg_model = None
        _cls_model = None


def _preprocess(pil_image: Image.Image, target_hw: tuple) -> np.ndarray:
    """Mirror training pipeline: PIL → 8-bit numpy → cv2 resize → RGB float32."""
    # Convert to numpy, force 8-bit (handles 16-bit medical PNGs)
    arr = np.array(pil_image)
    if arr.dtype != np.uint8:
        # Scale to 8-bit range (e.g. 16-bit DICOM-like PNGs)
        arr = (arr / arr.max() * 255).astype(np.uint8) if arr.max() > 0 else arr.astype(np.uint8)
        log.debug('Converted non-uint8 image (dtype was %s) to uint8', pil_image.mode)

    # Ensure 3-channel BGR (mirrors cv2.imread behaviour)
    if arr.ndim == 2:                        # grayscale
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:                  # RGBA
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    else:                                    # RGB → BGR
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    # Resize then convert BGR → RGB (exactly as training load_cls)
    arr = cv2.resize(arr, (target_hw[1], target_hw[0]))
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return np.expand_dims(arr.astype('float32') / 255.0, axis=0)


def predict(pil_image: Image.Image) -> dict:
    if _seg_model is None or _cls_model is None:
        log.error('Prediction attempted but models are not loaded.')
        return {'error': 'Models are not loaded. Place .h5 files in the models/ folder.'}

    try:
        seg_hw = _seg_model.input_shape[1:3]
        cls_hw = _cls_model.input_shape[1:3]
        log.debug('Input image size: %s', pil_image.size)

        # ── Segmentation ─────────────────────────────────────────────────
        log.debug('Running U-Net segmentation (target hw=%s)...', seg_hw)
        seg_input = _preprocess(pil_image, seg_hw)
        lung_mask = _seg_model.predict(seg_input, verbose=0)[0]
        log.debug('Lung mask shape: %s  max=%.3f  mean=%.3f',
                  lung_mask.shape, lung_mask.max(), lung_mask.mean())

        # ── Classification ────────────────────────────────────────────────
        log.debug('Running DenseNet classification (target hw=%s)...', cls_hw)
        cls_input = _preprocess(pil_image, cls_hw)
        raw = float(_cls_model.predict(cls_input, verbose=0)[0][0])
        log.debug('Raw sigmoid output: %.6f', raw)

        tb_prob     = raw
        normal_prob = 1.0 - raw
        confidence  = min(abs(tb_prob - 0.5) * 2.0, 0.85)

        if tb_prob > 0.7:
            risk = 'High'
        elif tb_prob > 0.3:
            risk = 'Medium'
        else:
            risk = 'Low'

        log.info('Prediction: %s  tb_prob=%.4f  confidence=%.4f  risk=%s',
                 'TB Detected' if tb_prob > 0.5 else 'Normal',
                 tb_prob, confidence, risk)

        return {
            'tb_probability':     round(tb_prob,     4),
            'normal_probability': round(normal_prob, 4),
            'confidence':         round(confidence,  4),
            'prediction':         'TB Detected' if tb_prob > 0.5 else 'Normal',
            'risk_level':         risk,
            'lung_mask':          lung_mask,
        }

    except Exception as exc:
        log.error('Prediction error: %s', exc, exc_info=True)
        return {'error': str(exc)}


def build_visualization(pil_image: Image.Image, result: dict) -> str:
    """Return base64-encoded PNG of the analysis figure."""
    lung_mask = result.get('lung_mask')
    tb_prob   = result.get('tb_probability', 0)

    cols = 3 if lung_mask is not None else 2
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 5))
    fig.patch.set_facecolor('#0f172a')

    def _style(ax, title):
        ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')

    # Panel 1 – original X-ray
    axes[0].imshow(pil_image, cmap='gray')
    _style(axes[0], 'Original X-ray')

    # Panel 2 – lung segmentation overlay
    if lung_mask is not None:
        seg_hw = (_seg_model.input_shape[1], _seg_model.input_shape[2])
        orig_resized = np.array(pil_image.convert('L').resize((seg_hw[1], seg_hw[0])))
        axes[1].imshow(orig_resized, cmap='gray')
        axes[1].imshow(lung_mask[:, :, 0], cmap='Greens', alpha=0.45)
        _style(axes[1], 'Lung Segmentation')
        bar_ax = axes[2]
    else:
        bar_ax = axes[1]

    # Panel – probability bar
    labels = ['Normal', 'TB']
    values = [1 - tb_prob, tb_prob]
    colors = ['#22c55e', '#ef4444']
    bars   = bar_ax.bar(labels, values, color=colors, width=0.5, edgecolor='white', linewidth=0.8)
    bar_ax.set_ylim(0, 1)
    bar_ax.set_facecolor('#1e293b')
    bar_ax.tick_params(colors='white')
    for spine in bar_ax.spines.values():
        spine.set_edgecolor('#334155')
    for bar, val in zip(bars, values):
        bar_ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                    f'{val*100:.1f}%', ha='center', va='bottom',
                    color='white', fontsize=10, fontweight='bold')
    _style(bar_ax, 'Prediction Probability')

    plt.tight_layout(pad=1.5)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode()
    plt.close(fig)
    return encoded
