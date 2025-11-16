import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import json

# -------- CONFIG --------
MODEL_PATH = "resnet18_skin_disease.pth"
CLASS_NAMES = ['flea_allergy', 'hotspot', 'mange', 'ringworm']
IMAGE_SIZE = (224, 224)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESPONSES_PATH = "responses.json"
# ------------------------

# Load model
@st.cache_resource
def load_model():
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model

model = load_model()

@st.cache_data
def load_responses():
    with open(RESPONSES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("skin_diseases", [])

RESPONSES = load_responses()

# Define transforms
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Streamlit UI
st.title("🐾 Mitran Skin Disease Detector")
st.write("Upload an image of the pet's skin and get a diagnosis.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Process & predict
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        pred = probs.argmax().item()
        confidence = probs[0][pred].item()

    st.success(f"🧠 Predicted: **{CLASS_NAMES[pred]}**")
    st.write(f"Confidence: `{confidence:.2%}`")
    label = CLASS_NAMES[pred]
    match = next((d for d in RESPONSES if d.get("label") == label), None)
    if match:
        st.subheader(match.get("title", ""))
        st.write(match.get("description", ""))
        st.write("Symptoms:")
        symptoms = match.get("symptoms", [])
        if symptoms:
            st.markdown("\n".join([f"- {item}" for item in symptoms]))
        st.write("Treatments:")
        treatments = match.get("treatments", [])
        if treatments:
            st.markdown("\n".join([f"- {item}" for item in treatments]))
        st.write("Homecare:")
        homecare = match.get("homecare", [])
        if homecare:
            st.markdown("\n".join([f"- {item}" for item in homecare]))
        note = match.get("note")
        if note:
            st.info(note)
