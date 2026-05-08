import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import densenet121
from PIL import Image
import json, os, random

# ── Config ──
CLASS_NAMES = [
    "Disturbed", "Merging", "Round Smooth", "In-between Smooth",
    "Cigar Smooth", "Barred Spiral", "Unbarred Tight Spiral",
    "Unbarred Loose Spiral", "Edge-on No Bulge", "Edge-on Bulge"
]
MODEL_PATH = "best_densenet.pth"
SAMPLES_DIR = "galaxy_samples"

# ── Load Model (cached) ──
@st.cache_resource
def load_model():
    model = densenet121()
    num_input = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Linear(num_input, 256), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(256, 128),       nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 10)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

# ── Inference ──
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict(model, img: Image.Image):
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    top_prob, top_idx = probs.max(0)
    return CLASS_NAMES[top_idx.item()], top_prob.item(), probs.numpy()

# ── UI ──
st.set_page_config(page_title="Galaxy Classifier")
st.title("Galaxy Classifier")
st.caption("Powered by DenseNet121 trained on Galaxy10 DECals")

model = load_model()

tab1, tab2 = st.tabs(["Upload Your Image", "Pick from Dataset"])

with tab1:
    uploaded = st.file_uploader("Upload a galaxy image", type=["png", "jpg", "jpeg"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(img, caption="Your image", width=300)
        
        with col2:
            label, conf, probs = predict(model, img)
            st.success(f"**Prediction:** {label}  ({conf*100:.1f}% confidence)")
            st.bar_chart({CLASS_NAMES[i]: float(probs[i]) for i in range(10)})

with tab2:
    with open(os.path.join(SAMPLES_DIR, "metadata.json")) as f:
        metadata = json.load(f)
    
    class_filter = st.selectbox("Filter by class (optional)", ["All"] + CLASS_NAMES)
    pool = metadata if class_filter == "All" else [m for m in metadata if m["class"].replace("_", " ") == class_filter]
    
    if st.button("Pick a Random Galaxy"):
        sample = random.choice(pool)
        img_path = os.path.join(SAMPLES_DIR, sample["filename"])
        img = Image.open(img_path).convert("RGB")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(img, caption=f"True label: {sample['class'].replace('_', ' ')}", width=300)
        
        with col2:
            label, conf, probs = predict(model, img)
            correct = label == sample["class"].replace("_", " ")
            
            if correct:
                st.success(f"Predicted: **{label}** ({conf*100:.1f}%) — Correct!")
            else:
                st.error(f"Predicted: **{label}** ({conf*100:.1f}%) — True: {sample['class'].replace('_', ' ')}")
            
            st.bar_chart({CLASS_NAMES[i]: float(probs[i]) for i in range(10)})