# app.py
import os
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from flask import Flask, render_template, request, redirect, url_for, flash
from flask_material import Material
from werkzeug.utils import secure_filename

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# >>> NEW: imports for severity
import cv2
from sklearn.cluster import KMeans
# <<< NEW

# -------------------------------------------------------
# Config
# -------------------------------------------------------
app = Flask(__name__)
Material(app)
app.secret_key = "change-this-to-a-strong-secret"

# Where uploads will be stored (served via /display/<filename>)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff"}

# If you want to derive names from training folders, set DATA_ROOT and uncomment the next block.
# DATA_ROOT = Path(r"C:\Users\Rohit94\Documents\Bone Marrow Cnacer\Datasets")
# class_names = [p.name for p in sorted(DATA_ROOT.iterdir()) if p.is_dir()]

# Keeping your explicit class order:
class_names = ['Lukemia', 'Lymphoma', 'MylonemaCancer', 'Non Cancer', 'Non Valid']
NUM_CLASSES = len(class_names)

IMG_SIZE = (224, 224)
CHANNELS = 3

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# -------------------------------------------------------
# Model definitions (two heads: softmax or logits)
# -------------------------------------------------------
def build_three_block_softmax(input_shape=(224, 224, 3), num_classes=NUM_CLASSES) -> keras.Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(1./255)(inputs)
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    return keras.Model(inputs, outputs, name='ThreeBlockSoftmax')

def build_three_block_logits(input_shape=(224, 224, 3), num_classes=NUM_CLASSES) -> keras.Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(1./255)(inputs)
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation=None, dtype='float32')(x)  # logits
    return keras.Model(inputs, outputs, name='ThreeBlockLogits')

def try_load_model() -> Tuple[keras.Model, bool]:
    """
    Returns: (model, is_logits)
    - Prefers a full SavedModel/Keras file 'best_simple_cnn.keras' (assumed softmax).
    - Else tries 'Bonemarrow.h5' weights with softmax head; if that fails, tries logits head.
    """
    model_path_keras = Path("best_simple_cnn.keras")
    weights_path_h5  = Path("Bonemarrow.h5")

    if model_path_keras.exists():
        m = keras.models.load_model(str(model_path_keras))
        # Detect if last activation is softmax
        last = m.layers[-1]
        is_logits = getattr(last, "activation", None) is None or getattr(last.activation, "__name__", "") != "softmax"
        print(f"[Model] Loaded full model: {model_path_keras} | logits={is_logits}")
        return m, is_logits

    if weights_path_h5.exists():
        # 1) try softmax head
        m = build_three_block_softmax(input_shape=IMG_SIZE+(CHANNELS,), num_classes=NUM_CLASSES)
        try:
            m.load_weights(str(weights_path_h5))
            print(f"[Model] Built softmax model and loaded weights: {weights_path_h5}")
            return m, False  # not logits
        except Exception as e:
            print(f"[Model] Softmax head failed to load weights: {e}")

        # 2) try logits head
        m = build_three_block_logits(input_shape=IMG_SIZE+(CHANNELS,), num_classes=NUM_CLASSES)
        try:
            m.load_weights(str(weights_path_h5))
            print(f"[Model] Built logits model and loaded weights: {weights_path_h5}")
            return m, True   # logits
        except Exception as e:
            print(f"[Model] Logits head failed to load weights: {e}")

    raise FileNotFoundError(
        "No model found. Provide 'best_simple_cnn.keras' (preferred) "
        "or 'Bonemarrow.h5' compatible with the 3-block CNN."
    )

MODEL, MODEL_IS_LOGITS = try_load_model()
MODEL.trainable = False

# -------------------------------------------------------
# Preprocessing (TIFF-safe, RGB, resize → (224,224))
# -------------------------------------------------------
def load_and_preprocess(path: str) -> np.ndarray:
    with Image.open(path) as im:
        try:
            im.seek(0)  # first page if multi-page TIFF
        except Exception:
            pass
        im = im.convert("RGB")
        im = im.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)  # (1, H, W, 3)

# -------------------------------------------------------
# >>> NEW: Severity helpers (K-Means on HSV)
# -------------------------------------------------------
SEVERITY_CLASSES = {"Lukemia", "Lymphoma", "MylonemaCancer"}

# Global thresholds (ratio of darkest-cluster pixels over the 224x224 image)
DEFAULT_THRESHOLDS = {"mild": 0.20, "moderate": 0.50}
# Optional per-class tuning (fill later if needed)
PER_CLASS_THRESHOLDS = {
    # "Lukemia":        {"mild": 0.18, "moderate": 0.45},
    # "Lymphoma":       {"mild": 0.20, "moderate": 0.50},
    # "MylonemaCancer": {"mild": 0.15, "moderate": 0.40},
}

def ratio_to_severity(ratio: float, cls_name: str) -> str:
    thr = PER_CLASS_THRESHOLDS.get(cls_name, DEFAULT_THRESHOLDS)
    if ratio < thr["mild"]:
        return "mild"
    elif ratio < thr["moderate"]:
        return "moderate"
    return "severe"

def kmeans_affected_ratio_from_path(img_path: str, k: int = 3, seed: int = 42,
                                    clean: bool = True, fg_only: bool = True) -> float:
    """
    Read image from disk, compute affected ratio using K-Means in HSV space.
    - Resize to 224x224 (as with the model)
    - Optionally mask bright/low-saturation background (fg_only)
    - Choose cluster with lowest V as 'abnormal'
    Returns ratio in [0,1].
    """
    bgr = cv2.imread(img_path)  # BGR
    if bgr is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    resized = cv2.resize(bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    H, W = IMG_SIZE
    flat = hsv.reshape(-1, 3).astype(np.float32)

    # foreground filter: keep non-paper pixels
    if fg_only:
        V = flat[:, 2]
        S = flat[:, 1]
        fg_mask = (V < 240) | (S > 30)
        if fg_mask.sum() < 50:  # fallback
            fg_mask = np.ones_like(V, dtype=bool)
        sel = flat[fg_mask]
    else:
        fg_mask = np.ones((flat.shape[0],), dtype=bool)
        sel = flat

    # speed guard via subsampling
    if sel.shape[0] > 50000:
        rng = np.random.RandomState(seed)
        idx = rng.choice(sel.shape[0], 50000, replace=False)
        km_data = sel[idx]
    else:
        km_data = sel

    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    km.fit(km_data)

    centers = km.cluster_centers_  # HSV centers
    # label every selected pixel to its nearest center
    dists = np.square(sel[:, None, :] - centers[None, :, :]).sum(axis=2)
    sel_labels = dists.argmin(axis=1)

    darkest_cluster = int(np.argmin(centers[:, 2]))  # by V channel
    # rebuild full-size mask for selected pixels
    mask_flat = np.zeros((flat.shape[0],), dtype=np.uint8)
    mask_flat[fg_mask] = (sel_labels == darkest_cluster).astype(np.uint8)
    mask = mask_flat.reshape(H, W)

    if clean:
        k3 = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3, iterations=1)

    ratio = float(mask.sum()) / float(mask.size)
    return ratio
# <<< NEW

# -------------------------------------------------------
# Routes
# -------------------------------------------------------
@app.route('/', methods=['GET', 'POST'])
def login():
    msg = ''
    if request.method == 'POST' and 'username' in request.form and 'password' in request.form:
        username = request.form['username']
        password = request.form['password']
        if username == "admin" and password == "admin":
            return render_template('index.html')
        else:
            msg = 'Incorrect username/password!'
    return render_template('login.html', msg=msg)

@app.route('/home')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/upload_image', methods=["POST"])
def upload_image():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        flash('No image selected for uploading')
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        batch = load_and_preprocess(save_path)           # (1, 224, 224, 3) float32
        preds = MODEL.predict(batch)[0]                  # (C,)

        # If model is logits, apply softmax here
        if MODEL_IS_LOGITS:
            probs = tf.nn.softmax(preds).numpy()
        else:
            probs = preds  # already softmax

        idx = int(np.argmax(probs))
        conf = float(probs[idx])  # 0..1
        pred_class = class_names[idx]

        # >>> NEW: compute severity only for cancer classes
        severity = "N/A"
        affected_ratio_pct = None
        if pred_class in SEVERITY_CLASSES:
            try:
                ratio = kmeans_affected_ratio_from_path(save_path, k=3, seed=42, clean=True, fg_only=True)
                severity = ratio_to_severity(ratio, pred_class)
                affected_ratio_pct = round(ratio * 100.0, 2)  # percentage for display
            except Exception as e:
                # If anything goes wrong, keep severity "N/A" and log
                print(f"[Severity] Error computing severity: {e}")
        # <<< NEW

        print("classname==========================================", pred_class)

        return render_template(
            'contact.html',
            filename=filename,
            aclass=pred_class,
            ascore=round(conf * 100.0, 2),
            res=idx,
            # >>> NEW: pass severity to template
            severity=severity,
            affected_ratio_pct=affected_ratio_pct
            # <<< NEW
        )

    flash("Unsupported file format. Allowed: " + ", ".join(sorted(ALLOWED_EXTENSIONS)))
    return redirect(request.url)

@app.route('/display/<filename>')
def display_image(filename):
    # Serves uploaded files as /static/uploads/<filename>
    return redirect(url_for('static', filename=f'uploads/{filename}'), code=301)

# -------------------------------------------------------
# Main
# -------------------------------------------------------
if __name__ == '__main__':
    # On Windows, set threaded=True for better responsiveness in dev
    app.run(debug=True, threaded=True)
