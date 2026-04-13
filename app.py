from fastapi import FastAPI
from pydantic import BaseModel
import torch
import clip
from PIL import Image
import base64
import io
import numpy as np

# ✅ Lazy OCR import
reader = None

def load_ocr():
    global reader
    if reader is None:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False)

# ✅ FastAPI app
app = FastAPI()

# ✅ CPU only (Railway safe)
device = "cpu"

# ✅ Lazy load CLIP
model = None
preprocess = None

def load_model():
    global model, preprocess
    if model is None:
        model, preprocess = clip.load("ViT-B/32", device=device)

# ✅ Domain labels
domain_prompts = [
    "Web development, frontend, backend, HTML, CSS, JavaScript, React, Node.js",
    "Artificial intelligence, deep learning, neural networks, AI research",
    "Machine learning, supervised learning, models, training data",
    "Cybersecurity, ethical hacking, network security, penetration testing",
    "Data science, data analysis, statistics, Python analytics"
]

class PostInput(BaseModel):
    text: str
    image_base64: str | None = None

def extract_main_domain(text):
    if not text:
        return "General"
    return text.split(",")[0].strip().title()

@app.get("/")
def home():
    return {"message": "AI Model Running 🚀"}

@app.post("/predict")
async def predict_domain(data: PostInput):
    load_model()

    combined_text = (data.text or "").strip()
    image_features = None

    # ✅ IMAGE + OCR
    if data.image_base64:
        try:
            image_bytes = base64.b64decode(data.image_base64.split(",")[-1])
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            # 🔹 OCR (Lazy load → safe)
            try:
                load_ocr()
                results = reader.readtext(np.array(image))
                extracted_text = " ".join([res[1] for res in results])
                combined_text += " " + extracted_text
            except Exception as e:
                print("OCR error:", e)

            # 🔹 CLIP image features
            processed_image = preprocess(image).unsqueeze(0).to(device)
            image_features = model.encode_image(processed_image)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        except Exception as e:
            print("Image error:", e)

    # ✅ CLEAN TEXT
    combined_text = combined_text.replace("\n", " ").strip()

    if not combined_text:
        combined_text = "general content"

    combined_text = combined_text[:100]

    # ✅ TEXT FEATURES
    text_inputs = clip.tokenize(domain_prompts).to(device)
    text_features_domain = model.encode_text(text_inputs)
    text_features_domain = text_features_domain / text_features_domain.norm(dim=-1, keepdim=True)

    text_features_post = model.encode_text(
        clip.tokenize([combined_text], truncate=True).to(device)
    )
    text_features_post = text_features_post / text_features_post.norm(dim=-1, keepdim=True)

    text_similarity = (text_features_post @ text_features_domain.T)

    # ✅ COMBINE IMAGE + TEXT
    if image_features is not None:
        image_similarity = (image_features @ text_features_domain.T)
        similarity = (text_similarity + image_similarity) / 2
    else:
        similarity = text_similarity

    similarity = similarity.softmax(dim=-1)

    scores = similarity[0].tolist()
    max_index = scores.index(max(scores))

    raw_domain = domain_prompts[max_index]
    final_domain = extract_main_domain(raw_domain)

    return {
        "domain_vector": scores,
        "dominant_domain": final_domain
    }