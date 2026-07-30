import os
import io
import gc
import numpy as np
from datetime import datetime
import pytz
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tf_keras as keras
from PIL import Image
import uvicorn

# Disable unnecessary TensorFlow logs and memory overhead
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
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


# 🌿 LIGHTWEIGHT GREEN / RICE LEAF COLOR CHECKER (PIL + NumPy)
def is_rice_leaf_color(image_bytes: bytes, min_green_percentage: float = 10.0) -> bool:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(image, dtype=np.int16)

        r = img_np[:, :, 0]
        g = img_np[:, :, 1]
        b = img_np[:, :, 2]

        # Conditional Check para sa Berde at Dilaw-Berde
        green_mask = (g > b) & (g > 40) & (g >= (r * 0.7))

        green_pixels = np.sum(green_mask)
        total_pixels = img_np.shape[0] * img_np.shape[1]
        green_percentage = (green_pixels / total_pixels) * 100

        print(f"🍃 Green / Leaf Color Ratio: {green_percentage:.2f}%")
        return green_percentage >= min_green_percentage
    except Exception as e:
        print(f"Color check error: {e}")
        return True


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
        image_bytes = await file.read()

        # 🛑 STEP 1: LIGHTWEIGHT COLOR CHECK
        if not is_rice_leaf_color(image_bytes, min_green_percentage=10.0):
            print("❌ No leaf colors detected. Declared as Not Rice Leaf.")
            manila_tz = pytz.timezone("Asia/Manila")
            current_time_str = datetime.now(manila_tz).strftime("%B %d, %Y at %I:%M:%S %p")
            
            gc.collect() # Clean RAM
            return {
                "filename": file.filename,
                "prediction": "Not Rice Leaf",
                "confidence": 0.0,
                "all_probabilities": {},
                "timestamp": current_time_str
            }

        # ✅ STEP 2: RUN MODEL
        processed_image = preprocess_image(image_bytes)
        
        predictions = model(processed_image, training=False).numpy()
        predicted_class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        result_label = classes[predicted_class_idx]
        
        all_probs_dict = {}
        for idx, cls in enumerate(classes):
            prob_percent = float(predictions[0][idx]) * 100
            all_probs_dict[cls] = round(prob_percent, 2)
        
        manila_tz = pytz.timezone("Asia/Manila")
        current_time = datetime.now(manila_tz)
        current_time_str = current_time.strftime("%B %d, %Y at %I:%M:%S %p")
        
        # Free up unused memory
        gc.collect()

        # 🔒 Confidence Threshold Check (80.0%)
        CONFIDENCE_THRESHOLD = 80.0

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "filename": file.filename,
                "prediction": "Not Rice Leaf",
                "confidence": round(confidence, 2),
                "all_probabilities": all_probs_dict,
                "timestamp": current_time_str
            }

        return {
            "filename": file.filename,
            "prediction": result_label,
            "confidence": round(confidence, 2),
            "all_probabilities": all_probs_dict,
            "timestamp": current_time_str
        }

    except Exception as e:
        gc.collect()
        raise HTTPException(status_code=500, detail=f"Error processing prediction: {str(e)}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)