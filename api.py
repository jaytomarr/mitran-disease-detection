from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import models, transforms
from PIL import Image
import json
from io import BytesIO

MODEL_PATH = "resnet18_skin_disease.pth"
CLASS_NAMES = ["flea_allergy", "hotspot", "mange", "ringworm"]
IMAGE_SIZE = (224, 224)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESPONSES_PATH = "responses.json"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

model = None
responses = None
startup_error = None

@app.on_event("startup")
def startup_event():
    global model, responses, startup_error
    try:
        m = models.resnet18(pretrained=False)
        m.fc = torch.nn.Linear(m.fc.in_features, len(CLASS_NAMES))
        m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        m.eval().to(DEVICE)
        model = m
        with open(RESPONSES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        responses = data.get("skin_diseases", [])
        startup_error = None
    except Exception as e:
        startup_error = str(e)

@app.get("/health")
def health():
    ok = model is not None and responses is not None and startup_error is None
    return {"status": "ok" if ok else "initializing", "error": startup_error}

@app.get("/labels")
def labels():
    return {"labels": CLASS_NAMES}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not ready: {startup_error}")
    data = await file.read()
    image = Image.open(BytesIO(data)).convert("RGB")
    inp = transform(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        output = model(inp)
        probs = torch.softmax(output, dim=1)
        pred_idx = int(probs.argmax().item())
        confidence = float(probs[0][pred_idx].item() * 100.0)
    label = CLASS_NAMES[pred_idx]
    match = next((d for d in responses if d.get("label") == label), None)
    payload = {
        "label": label,
        "confidence": round(confidence, 2),
        "title": match.get("title") if match else "",
        "description": match.get("description") if match else "",
        "symptoms": match.get("symptoms") if match else [],
        "treatments": match.get("treatments") if match else [],
        "homecare": match.get("homecare") if match else [],
        "note": match.get("note") if match else ""
    }
    return JSONResponse(payload)