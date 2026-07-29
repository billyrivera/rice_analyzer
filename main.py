import os
import io
import numpy as np
from datetime import datetime
import pytz
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tf_keras as keras
from PIL import Image
import uvicorn

# Disable Google Auth / GCE checks to prevent unnecessary metadata/JWT lookups
os.environ["NO_GCE_CHECK"] = "True"
os.environ["GOOGLE_AUTH_SUPPRESS_CREDENTIALS_WARNINGS"] = "True"

# 1. Initialize FastAPI App
app = FastAPI(title="Rice Disease Analyzer API")

# Enable CORS for mobile & web frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Config and Path Setup
LABELS_PATH = "labels.txt"
MODEL_PATH = "efficientnet_model.h5"
IMG_SIZE = (224, 224)

# Load disease categories/labels
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r") as f:
        classes = []
        for line in f.readlines():
            clean_line = line.strip()
            label = ''.join([i for i in clean_line if not i.isdigit()]).strip()
            if label:
                classes.append(label)
    print(f"🌿 Loaded classes: {classes}")
else:
    classes = ["Healthy", "Tungro", "Zinc Deficiency"]
    print(f"⚠️ labels.txt not found. Using default classes: {classes}")

# Load Keras Model
print("🧠 Loading EfficientNet model...")
try:
    model = keras.models.load_model(MODEL_PATH, compile=False)
    print("✨ Model loaded successfully and ready!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


# 3. Helper Function for Image Preprocessing
def preprocess_image(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


# 4. Endpoints
@app.get("/")
def read_root():
    return {"message": "Rice Disease Analyzer API is running!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="AI Model is not loaded on the server.")
    
    try:
        # Process uploaded image
        image_bytes = await file.read()
        processed_image = preprocess_image(image_bytes)
        
        # Run inference standalone
        predictions = model(processed_image, training=False).numpy()
        predicted_class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        result_label = classes[predicted_class_idx]
        
        # Compute individual class probabilities
        all_probs_dict = {}
        for idx, cls in enumerate(classes):
            prob_percent = float(predictions[0][idx]) * 100
            all_probs_dict[cls] = round(prob_percent, 2)
        
        manila_tz = pytz.timezone("Asia/Manila")
        current_time = datetime.now(manila_tz)
        current_time_str = current_time.strftime("%B %d, %Y at %I:%M:%S %p")
        
        return {
            "filename": file.filename,
            "prediction": result_label,
            "confidence": round(confidence, 2),
            "all_probabilities": all_probs_dict,
            "timestamp": current_time_str
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing prediction: {str(e)}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)