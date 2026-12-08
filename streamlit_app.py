import os
import tempfile
import torch
import cv2
import timm
import streamlit as st
from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="AI Media Detector", page_icon="🔍")
st.title("🔍 AI Media Detector")
st.write("Upload any **Image** or **Video** to check whether it is real or AI-generated.")

@st.cache_resource
def load_model():
    weights_path = hf_hub_download(
        repo_id="uivrs/ai-media-detector-model",
        filename="my_ai_detector.pth",
        token=st.secrets["HF_TOKEN"]
    )
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model

model = load_model()
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

uploaded = st.file_uploader("Upload Image or Video", type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi"])

if uploaded is not None:
    with st.spinner("Analyzing media..."):
        if uploaded.name.lower().endswith((".mp4", ".mov", ".avi")):
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded.read())
            cap = cv2.VideoCapture(tfile.name)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total // 15)
            scores = []
            for idx in range(0, total, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    break
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    scores.append(torch.sigmoid(model(transform(img).unsqueeze(0))).item())
            cap.release()
            avg_real = sum(scores) / len(scores) if scores else 0.5
        else:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Uploaded Image", use_container_width=True)
            with torch.no_grad():
                avg_real = torch.sigmoid(model(transform(img).unsqueeze(0))).item()

        ai_pct = avg_real * 100
        real_pct = 100.0 - ai_pct
        if ai_pct > 50:
            st.error(f"🚨 **AI-GENERATED** (Confidence: {ai_pct:.2f}%)")
        else:
            st.success(f"✅ **REAL CAMERA MEDIA** (Confidence: {real_pct:.2f}%)")
        st.progress(int(ai_pct), text=f"AI Probability: {ai_pct:.2f}% | Real Probability: {real_pct:.2f}%")
