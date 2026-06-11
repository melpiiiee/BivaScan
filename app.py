from flask import Flask, request, jsonify, render_template
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "model_weights.weights.h5")

def build_model():
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras import layers, models

    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs, outputs)
    model.load_weights(WEIGHTS_PATH)
    return model

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Load model (lazy load, cached after first call)
        if not hasattr(app, "_model"):
            if not os.path.exists(WEIGHTS_PATH):
                return jsonify({"error": "Weights file tidak ditemukan. Letakkan model_weights.weights.h5 di folder yang sama dengan app.py"}), 500
            app._model = build_model()

        # Preprocess image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        # Predict
        prob = float(app._model.predict(arr, verbose=0)[0][0])
        is_unsafe = prob > 0.5
        confidence = prob if is_unsafe else 1 - prob
        label = "Tidak Layak" if is_unsafe else "Layak"
        risk = "HIGH" if is_unsafe else "LOW"

        # Encode image for preview
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        ext = file.content_type or "image/jpeg"

        return jsonify({
            "label": label,
            "is_unsafe": is_unsafe,
            "confidence": round(confidence * 100, 1),
            "risk": risk,
            "image": f"data:{ext};base64,{img_b64}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)