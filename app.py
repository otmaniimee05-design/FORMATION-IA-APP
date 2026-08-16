import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
import numpy as np
from flask import Flask, request, render_template
import keras

app = Flask(__name__)

# Configure upload directory inside 'static' so Flask can serve images to the browser
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Model configuration
MODEL_PATH = "modele_cnn_cats_dogs_final.h5"
IMG_HEIGHT = 150
IMG_WIDTH = 150
CLASS_NAMES = ['Cat', 'Dog']

# Load model
print("Loading model...")
model = keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

def preprocess_image(image_path):
    # Load and resize the image
    img = keras.utils.load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    # Convert to array and normalize (scale pixels between 0 and 1)
    img_array = keras.utils.img_to_array(img)
    img_array = img_array * (1.0 / 255.0)
    # Expand dimensions so it matches the input shape the model expects: (1, 150, 150, 3)
    return np.expand_dims(img_array, axis=0)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Check if a file was uploaded
        if "file" not in request.files:
            return render_template("index.html", error="No file uploaded.")
        
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", error="No selected file.")

        if file:
            # Save the file locally
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

            # Process image and predict
            processed_img = preprocess_image(file_path)
            predictions = model.predict(processed_img)
            
            # Get the result
            predicted_class_index = int(np.argmax(predictions[0]))
            predicted_label = CLASS_NAMES[predicted_class_index]
            confidence = float(np.max(predictions[0]) * 100)

            # Format the path so the HTML can display the image
            web_image_path = f"/{file_path.replace(os.sep, '/')}"

            return render_template(
                "index.html",
                prediction=predicted_label,
                confidence=f"{confidence:.2f}%",
                image_path=web_image_path
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)