import os
import io
import json
import numpy as np
from datetime import datetime
import pytz
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tf_keras as keras
from PIL import Image

import firebase_admin
from firebase_admin import credentials, firestore
import uvicorn

# 1. Initialize FastAPI App
app = FastAPI(title="Rice Disease Analyzer API")

# Enable CORS so frontend/mobile can connect easily
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Initialize Firebase Admin SDK (Supports file & Render Environment Variable)
try:
    if os.path.exists("serviceAccountKey.json"):
        cred = credentials.Certificate("serviceAccountKey.json")
        firebase_admin.initialize_app(cred)
        print("🔥 Firebase connected locally using serviceAccountKey.json!")
    elif "FIREBASE_CREDENTIALS" in os.environ:
        firebase_config = json.loads(os.environ["FIREBASE_CREDENTIALS"])
        cred = credentials.Certificate(firebase_config)
        firebase_admin.initialize_app(cred)
        print("🔥 Firebase connected on Render using Environment Variable!")
    else:
        print("⚠️ No Firebase credentials found.")
    
    db = firestore.client()
except Exception as e:
    print(f"❌ Failed to connect to Firebase: {e}")
    db = None

# 3. Load Labels and Model Config
LABELS_PATH = "labels.txt"
MODEL_PATH = "efficientnet_model.h5"
IMG_SIZE = (224, 224)

if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r") as f:
        classes = []
        for line in f.readlines():
            clean_line = line.strip()
            label = ''.join([i for i in clean_line if not i.isdigit()]).strip()
            if label:
                classes.append(label)
    print(f"🌿 Loaded and cleaned classes: {classes}")
else:
    classes = ["Healthy", "Tungro", "Zinc Deficiency"]
    print(f"⚠️ labels.txt not found. Using default classes: {classes}")

# Load Model
print("🧠 Loading EfficientNet model...")
try:
    model = keras.models.load_model(MODEL_PATH)
    print("✨ Model loaded successfully and ready!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


# 4. Helper Function to Process Image
def preprocess_image(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


# 5. API Endpoints
@app.get("/")
def read_root():
    return {"message": "Rice Disease Analyzer API is running!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="AI Model is not loaded on the server.")
    
    try:
        image_bytes = await file.read()
        processed_image = preprocess_image(image_bytes)
        
        predictions = model.predict(processed_image)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        result_label = classes[predicted_class_idx]
        
        all_probs_dict = {}
        for idx, cls in enumerate(classes):
            prob_percent = float(predictions[0][idx]) * 100
            all_probs_dict[cls] = round(prob_percent, 2)
        
        manila_tz = pytz.timezone("Asia/Manila")
        current_time = datetime.now(manila_tz)
        current_time_str = current_time.strftime("%B %d, %Y at %I:%M:%S %p")
        
        result_data = {
            "filename": file.filename,
            "prediction": result_label,
            "confidence": round(confidence, 2),
            "all_probabilities": all_probs_dict,
            "timestamp": current_time_str
        }
        
        if db is not None:
            timestamp_key = int(current_time.timestamp())
            inverted_key = 9999999999 - timestamp_key
            custom_doc_id = f"{inverted_key}_{current_time.strftime('%Y%m%d_%H%M%S')}"
            
            db.collection("predictions").document(custom_doc_id).set(result_data)
            print(f"💾 Saved to Firestore with ID {custom_doc_id}: {result_label} ({round(confidence, 2)}%)")
        else:
            print("⚠️ Progress not saved: Firestore client is offline.")
            
        return result_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing prediction: {str(e)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)