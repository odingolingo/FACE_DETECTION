from flask import Flask, render_template, request
import sqlite3
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Configuration
UPLOAD_FOLDER = 'uploads'
DB_PATH = 'database.db'
MODEL_PATH = 'face_emotionModel.h5'
IMG_SIZE = (48,48)
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model
model = load_model(MODEL_PATH)

# Database setup
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            image_path TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Routes
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Get form data
        name = request.form['name']
        email = request.form['email']
        file = request.files['photo']

        if file:
            # Save uploaded photo
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Preprocess image
            img = image.load_img(filepath, target_size=IMG_SIZE, color_mode='grayscale')
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict emotion
            preds = model.predict(img_array)
            emotion = EMOTIONS[np.argmax(preds)]

            # Save to database
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("INSERT INTO users (name, email, image_path) VALUES (?, ?, ?)",
                      (name, email, filepath))
            conn.commit()
            conn.close()

            # Return result
            return render_template('index.html', result=f"You are {emotion}.")
    return render_template('index.html', result=None)

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
