from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse
from ultralytics import YOLO
from PIL import Image
import io
import numpy as np

app = FastAPI()

# Load your YOLOv8 model
model = YOLO("model.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image bytes
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Convert PIL image to numpy array (YOLOv8 expects this)
        img_np = np.array(img)

        # Run prediction
        results = model.predict(img_np)

        # Get result image with bounding boxes
        result_img = results[0].plot()  # returns numpy array

        # Convert numpy array back to PIL Image
        result_img_pil = Image.fromarray(result_img)

        # Save to a BytesIO object
        buf = io.BytesIO()
        result_img_pil.save(buf, format="JPEG")
        buf.seek(0)

        # Return as streaming response
        return StreamingResponse(buf, media_type="image/jpeg")
    
    except Exception as e:
        return {"error": str(e)}
