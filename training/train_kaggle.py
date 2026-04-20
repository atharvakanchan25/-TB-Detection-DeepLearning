# ============================================================
# TB Detection — Kaggle GPU Training Script
# ============================================================
# Datasets needed on Kaggle:
#   1. chest-x-ray-lungs-segmentation
#   2. tuberculosis-tb-chest-xray-dataset
#
# After training, download from /kaggle/working/:
#   unet_model_best.h5
#   densenet_model_best.h5
# Place both files in  TB-Detection/models/
# ============================================================

import os, cv2, numpy as np, tensorflow as tf
from tqdm import tqdm
from PIL import Image
from sklearn.model_selection import train_test_split, KFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, UpSampling2D,
                                      concatenate, BatchNormalization, Activation,
                                      Dense, GlobalAveragePooling2D, Dropout)
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SEG_IMAGES = '/kaggle/input/chest-x-ray-lungs-segmentation/Chest-X-Ray/Chest-X-Ray/image'
SEG_MASKS  = '/kaggle/input/chest-x-ray-lungs-segmentation/Chest-X-Ray/Chest-X-Ray/mask'
CLS_NORMAL = '/kaggle/input/tuberculosis-tb-chest-xray-dataset/TB_Chest_Radiography_Database/Normal'
CLS_TB     = '/kaggle/input/tuberculosis-tb-chest-xray-dataset/TB_Chest_Radiography_Database/Tuberculosis'
OUT        = '/kaggle/working'

SEG_SIZE = (256, 256)
CLS_SIZE = (224, 224)

# ── 1. Segmentation data ──────────────────────────────────────────────────
print("=== Loading segmentation data ===")

def load_seg(img_dir, mask_dir, size):
    imgs, masks = [], []
    for f_img, f_mask in tqdm(zip(sorted(os.listdir(img_dir)),
                                   sorted(os.listdir(mask_dir))), total=704):
        img  = cv2.imread(os.path.join(img_dir,  f_img),  cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(mask_dir, f_mask), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None: continue
        imgs.append(cv2.resize(img,  size) / 255.0)
        masks.append(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) / 255.0)
    X = np.expand_dims(np.array(imgs,  dtype='float32'), -1)
    y = np.expand_dims(np.array(masks, dtype='float32'), -1)
    return np.repeat(X, 3, axis=-1), y   # grayscale → 3-ch for U-Net

Xs, ys = load_seg(SEG_IMAGES, SEG_MASKS, SEG_SIZE)
Xs_tr, Xs_val, ys_tr, ys_val = train_test_split(Xs, ys, test_size=.2, random_state=42)
print(f"Seg train={Xs_tr.shape}  val={Xs_val.shape}")

# ── 2. U-Net ──────────────────────────────────────────────────────────────
def unet(shape=(256,256,3)):
    def cb(x, f):
        for _ in range(2):
            x = Conv2D(f, 3, padding='same')(x)
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
        return x
    inp = Input(shape)
    c1=cb(inp,32);  p1=MaxPooling2D()(c1)
    c2=cb(p1, 64);  p2=MaxPooling2D()(c2)
    c3=cb(p2,128);  p3=MaxPooling2D()(c3)
    c4=cb(p3,256);  p4=MaxPooling2D()(c4)
    c5=cb(p4,512)
    u6=UpSampling2D()(c5); c6=cb(concatenate([u6,c4]),256)
    u7=UpSampling2D()(c6); c7=cb(concatenate([u7,c3]),128)
    u8=UpSampling2D()(c7); c8=cb(concatenate([u8,c2]), 64)
    u9=UpSampling2D()(c8); c9=cb(concatenate([u9,c1]), 32)
    out = Conv2D(1, 1, activation='sigmoid')(c9)
    return Model(inp, out)

# ── 3. Train U-Net ────────────────────────────────────────────────────────
print("\n=== Training U-Net ===")
seg_model = unet()
seg_model.compile(Adam(1e-4), 'binary_crossentropy', ['accuracy'])

seg_aug = ImageDataGenerator(rotation_range=10, width_shift_range=.05,
                              height_shift_range=.05, horizontal_flip=True)
seg_model.fit(
    seg_aug.flow(Xs_tr, ys_tr, batch_size=16),
    steps_per_epoch=len(Xs_tr)//16,
    validation_data=(Xs_val, ys_val),
    epochs=50,
    callbacks=[
        ModelCheckpoint(f'{OUT}/unet_model_best.h5', monitor='val_loss',
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=4, min_lr=1e-6),
    ],
    verbose=1,
)
print("U-Net saved → unet_model_best.h5")

# ── 4. Classification data ────────────────────────────────────────────────
print("\n=== Loading classification data ===")

def load_cls(folder, label, size):
    imgs, lbls = [], []
    for f in tqdm(os.listdir(folder), desc=f'label={label}'):
        img = cv2.imread(os.path.join(folder, f))
        if img is None: continue
        img = cv2.cvtColor(cv2.resize(img, size), cv2.COLOR_BGR2RGB)
        imgs.append(img / 255.0)
        lbls.append(label)
    return imgs, lbls

n_imgs, n_lbls = load_cls(CLS_NORMAL, 0, CLS_SIZE)   # Normal = 0
t_imgs, t_lbls = load_cls(CLS_TB,     1, CLS_SIZE)   # TB     = 1

X = np.array(n_imgs + t_imgs, dtype='float32')
y = np.array(n_lbls + t_lbls, dtype='float32')

# Verify labels
for u, c in zip(*np.unique(y, return_counts=True)):
    print(f"  label {int(u)} ({'Normal' if u==0 else 'TB'}): {c}")

idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.15,
                                            random_state=42, stratify=y)
cw = compute_class_weight('balanced', classes=np.array([0,1]), y=y_tr)
class_weight = {0: cw[0], 1: cw[1]}
print(f"Class weights: Normal={cw[0]:.3f}  TB={cw[1]:.3f}")

# ── 5. DenseNet121 ────────────────────────────────────────────────────────
def build_densenet(unfreeze=30):
    base = DenseNet121(weights='imagenet', include_top=False,
                       input_shape=(224,224,3))
    for l in base.layers:           l.trainable = False
    for l in base.layers[-unfreeze:]: l.trainable = True
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation='relu')(x)
    x = Dropout(.4)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(.3)(x)
    out = Dense(1, activation='sigmoid')(x)
    m = Model(base.input, out)
    m.compile(Adam(1e-4), 'binary_crossentropy', ['accuracy'])
    return m

# ── 6. 5-Fold CV ──────────────────────────────────────────────────────────
print("\n=== Training DenseNet121 (5-fold CV) ===")
cls_aug = ImageDataGenerator(rotation_range=15, width_shift_range=.1,
                              height_shift_range=.1, horizontal_flip=True,
                              zoom_range=.1, brightness_range=[.8,1.2])

best_acc, best_fold = -1, -1
for fold, (tr_i, val_i) in enumerate(KFold(5, shuffle=True, random_state=42)
                                      .split(X_tr, y_tr), 1):
    print(f"\n--- Fold {fold}/5 ---")
    Xf_tr, Xf_val = X_tr[tr_i], X_tr[val_i]
    yf_tr, yf_val = y_tr[tr_i], y_tr[val_i]

    m = build_densenet()
    m.fit(
        cls_aug.flow(Xf_tr, yf_tr, batch_size=16),
        steps_per_epoch=len(Xf_tr)//16,
        validation_data=(Xf_val, yf_val),
        epochs=40,
        class_weight=class_weight,
        callbacks=[
            ModelCheckpoint(f'{OUT}/densenet_fold_{fold}.h5',
                            monitor='val_accuracy', save_best_only=True, verbose=0),
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=3, min_lr=1e-6),
        ],
        verbose=1,
    )
    _, acc = m.evaluate(Xf_val, yf_val, verbose=0)
    print(f"Fold {fold} val_acc={acc:.4f}")
    if acc > best_acc:
        best_acc, best_fold = acc, fold

print(f"\nBest fold: {best_fold}  val_acc={best_acc:.4f}")
import shutil
shutil.copy(f'{OUT}/densenet_fold_{best_fold}.h5', f'{OUT}/densenet_model_best.h5')
print("DenseNet saved → densenet_model_best.h5")

# ── 7. Test-set evaluation ────────────────────────────────────────────────
print("\n=== Test-set evaluation ===")
best = tf.keras.models.load_model(f'{OUT}/densenet_model_best.h5')
prob = best.predict(X_te, batch_size=16).flatten()
pred = (prob > .5).astype(int)
print(classification_report(y_te, pred, target_names=['Normal','TB']))
print(f"ROC-AUC: {roc_auc_score(y_te, prob):.4f}")

# ── 8. Confirm shapes ─────────────────────────────────────────────────────
seg = tf.keras.models.load_model(f'{OUT}/unet_model_best.h5')
cls = tf.keras.models.load_model(f'{OUT}/densenet_model_best.h5')
print(f"\nU-Net input shape    : {seg.input_shape}")
print(f"DenseNet input shape : {cls.input_shape}")
print("\nDownload both .h5 files and place them in  TB-Detection/models/")
