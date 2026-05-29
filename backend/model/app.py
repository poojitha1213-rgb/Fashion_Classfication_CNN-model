
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import json
import traceback

app = Flask(__name__)

CORS(app)

# Load Model
model = tf.keras.models.load_model(
    'model/apparel_model.h5'
)

# Load Classes
with open('class_names.json', 'r') as f:

    class_names = json.load(f)

# Test Route
@app.route('/test')
def test():

    return jsonify({
        "message": "Backend Working"
    })

# Predict Route
@app.route('/predict', methods=['POST'])
def predict():

    try:

        # Check File
        if 'file' not in request.files:

            return jsonify({
                'error': 'No file uploaded'
            })

        file = request.files['file']

        # Open Image
        img = Image.open(file).convert('RGB')

        # Resize Image
        img = img.resize((160, 160))

        # Convert to numpy
        img_array = np.array(img)

        # Normalize
        img_array = img_array / 255.0

        # Expand dimensions
        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        print("Image Shape:", img_array.shape)

        # Predict
        predictions = model.predict(img_array)

        print("Predictions:", predictions)

        predicted_class = np.argmax(predictions[0])

        confidence = float(
            np.max(predictions[0])
        )

        category = class_names[predicted_class]

        return jsonify({
            'category': category,
            'confidence': confidence
        })

    except Exception as e:

        print(traceback.format_exc())

        return jsonify({
            'error': str(e)
        })

if __name__ == '__main__':

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )

