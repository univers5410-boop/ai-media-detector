import tempfile
import torch
import cv2
import timm
import streamlit as st
from PIL import Image, ImageFile
from torchvision import transforms
from huggingface_hub import hf_hub_download

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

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
    model = timm.create_model("convnext_small.fb_in22k_ft_in1k_384", pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model

model = load_model()

to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_real_score(pil_img, use_five_crop=True):
    w, h = pil_img.size
    if w >= 384 and h >= 384:
        crops = [
            pil_img.crop(((w - 384) // 2, (h - 384) // 2, (w - 384) // 2 + 384, (h - 384) // 2 + 384))
        ]
        if use_five_crop:
            crops.extend([
                pil_img.crop((0, 0, 384, 384)),
                pil_img.crop((w - 384, 0, w, 384)),
                pil_img.crop((0, h - 384, 384, h)),
                pil_img.crop((w - 384, h - 384, w, h)),
            ])
    else:
        crops = [pil_img.resize((384, 384), Image.BILINEAR)]

    batch = torch.stack([to_tensor(c) for c in crops])
    with torch.no_grad():
        probs = torch.sigmoid(model(batch)).squeeze(1)
    return probs.mean().item()

uploaded = st.file_uploader("Upload Image or Video", type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi"])

if uploaded is not None:
    with st.spinner("Analyzing media..."):
        if uploaded.name.lower().endswith((".mp4", ".mov", ".avi")):
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded.read())
            cap = cv2.VideoCapture(tfile.name)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total // 12)
            scores = []
            for idx in range(0, total, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    break
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                scores.append(predict_real_score(img, use_five_crop=False))
            cap.release()
            avg_real = sum(scores) / len(scores) if scores else 0.5
        else:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Uploaded Image", use_container_width=True)
            avg_real = predict_real_score(img, use_five_crop=True)

        # Label mapping from training: {'ai': 0, 'real': 1}
        real_pct = avg_real * 100.0
        ai_pct = 100.0 - real_pct

        if ai_pct > 50:
            st.error(f"🚨 **AI-GENERATED** (Confidence: {ai_pct:.2f}%)")
        else:
            st.success(f"✅ **REAL CAMERA MEDIA** (Confidence: {real_pct:.2f}%)")
        st.progress(int(ai_pct), text=f"AI Probability: {ai_pct:.2f}% | Real Probability: {real_pct:.2f}%")
