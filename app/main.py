from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
import io
from PIL import Image
from fastapi.middleware.cors import CORSMiddleware

from app.services.process_bubble import process_bubble_auto  
from app.services.detect_bubbles import detect_bubbles  
from app.services.add_text import add_text  
from app.services.process_bubble import process_bubble_preserve_gradient 
from app.services.ocr.chrome_lens_ocr import ChromeLensOCR
from app.services.ocr.ocr_config import run_ocr
from app.services.translator.ollama import translate_batch_ollama
from app.services.translator.gemma import translate_batch_gemma
from app.services.translator.gpt import TranslateImageService

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*"  
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "model/best.pt"
FONT_PATH = "arial.ttf"

def read_image(file: UploadFile):
    image_bytes = file.file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = np.array(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


async def process_single_image(
    image,
    src_lang = "en",
    target_lang = "vi",
    model = "qwen",
    enable_black_bubble=True
):
    """Process a single image and redraw translated text inside bubbles."""

    

    results = detect_bubbles(MODEL_PATH, image, enable_black_bubble)

    if not results:
        return image

    bubble_data = []
    texts_to_translate = []

    # ======================
    # PHASE 1: OCR + COLLECT
    # ======================
    
    for result in results:

        if len(result) >= 7:
            x1, y1, x2, y2, score, class_id, is_dark = result[:7]
        else:
            x1, y1, x2, y2, score, class_id = result[:6]
            is_dark = 0

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # clamp
        h, w = image.shape[:2]
        x1 = max(0, min(w, x1))
        y1 = max(0, min(h, y1))
        x2 = max(0, min(w, x2))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        bubble = image[y1:y2, x1:x2]
        if bubble.size == 0:
            continue

        # OCR
        text = run_ocr(bubble, src_lang)
        print(f"OCR: {text}")

        if not text or not text.strip():
            continue

        # CLEAN bubble (chưa render)
        processed, contour, is_dark_bubble, bg_color = process_bubble_auto(
            bubble,
            force_dark=(is_dark == 1)
        )

        bubble_data.append({
            "coords": (x1, y1, x2, y2),
            "image": processed,
            "contour": contour,
            "is_dark": is_dark_bubble
        })

        texts_to_translate.append(text)

    # PHASE 2: BATCH TRANSLATE (OLLAMA)
    # ======================
    translated_texts = None
    if model == "qwen":
        translated_texts = await translate_batch_ollama(texts_to_translate, target_lang)
    elif model == "gemma":
        translated_texts = await translate_batch_gemma(texts_to_translate, src_lang, target_lang)

    else:
        translated_texts = await translate_batch_ollama(texts_to_translate, target_lang)
    print(f"Ollama {model}: {translated_texts}")
    
    # ======================
    # fallback safety 
    # ======================
    if (
        not translated_texts
        or not isinstance(translated_texts, list)
        or len(translated_texts) != len(texts_to_translate)
        or any(t is None or t == "" for t in translated_texts)
    ):
        print(" Fallback về text gốc")
        translated_texts = texts_to_translate
    # ======================
    # PHASE 3: DRAW BACK
    # ======================
    for data, text in zip(bubble_data, translated_texts):

        x1, y1, x2, y2 = data["coords"]

        text_color = (255, 255, 255) if data["is_dark"] else (0, 0, 0)

        rendered = add_text(
            data["image"],
            text,
            FONT_PATH,
            data["contour"],
            text_color
        )

        image[y1:y2, x1:x2] = rendered

    return image


app.mount("/static", StaticFiles(directory="static"), name="static")
@app.get("/")
def home():
    return FileResponse("template/index.html")


@app.post("/detect-bubbles/")
async def detect_bubbles_api(
    file: UploadFile = File(...),
    enable_black_bubble: bool = Form(True)
):
    image = read_image(file)

    detections = detect_bubbles(
        model_path=MODEL_PATH,
        image_input=image,
        enable_black_bubble=enable_black_bubble
    )

    # format lại cho dễ đọc
    result = []
    for det in detections:
        x1, y1, x2, y2, conf, cls = det[:6]
        is_dark = det[6] if len(det) > 6 else 0

        result.append({
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "confidence": float(conf),
            "class_id": int(cls),
            "is_dark_bubble": int(is_dark)
        })

    return {
        "count": len(result),
        "detections": result
    }

@app.post("/process-bubble/")
async def process_bubble_api(
    file: UploadFile = File(...),
    force_dark: bool = Form(False)
):
    image = read_image(file)

    processed, contour, is_dark, color = process_bubble_auto(
        image=image,
        force_dark=force_dark
    )

    # encode ảnh trả về
    _, buffer = cv2.imencode(".jpg", processed)

    # convert contour để trả JSON
    contour_list = contour.reshape(-1, 2).tolist()

    return {
        "is_dark_bubble": is_dark,
        "fill_color": color,
        "contour_points": contour_list
    }

@app.post("/add-text/")
async def add_text_api(
    file: UploadFile = File(...),
    text: str = Form(...),
    font_path: str = Form("arial.ttf")
):
    image = read_image(file)

    # fake contour nếu test nhanh (full image)
    h, w = image.shape[:2]
    contour = np.array([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ], dtype=np.int32)

    result = add_text(
        image=image,
        text=text,
        font_path=font_path,
        bubble_contour=contour,
        text_color=(0, 0, 0)
    )

    _, buffer = cv2.imencode(".jpg", result)

    return {
        "status": "ok",
        "text": text,
        "font": font_path
    }

# giả lập OCR (bạn thay PaddleOCR sau)
def fake_ocr(image_crop):
    return "Hello world"


# giả lập translate (bạn thay Ollama sau)
def fake_translate(text, lang="vi"):
    return f"[VI] {text}"


@app.post("/translate/")
async def translate_image(
    file: UploadFile = File(...),
):
    image = read_image(file)

    detections = detect_bubbles(MODEL_PATH, image)

    for det in detections:
        x1, y1, x2, y2 = map(int, det[:4])

        bubble = image[y1:y2, x1:x2].copy()

        # clean bubble
        cleaned, contour, is_dark, color = process_bubble_auto(bubble)

        # OCR + translate
        text = fake_ocr(bubble)
        translated = fake_translate(text)

        # full contour
        h, w = bubble.shape[:2]
        contour_full = np.array([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ], dtype=np.int32)

        # render text
        rendered = add_text(
            cleaned,
            translated,
            FONT_PATH,
            contour_full,
            text_color=(0, 0, 0)
        )

        # paste back
        image[y1:y2, x1:x2] = rendered

    # ===== convert to image response =====
    _, buffer = cv2.imencode(".jpg", image)

    return StreamingResponse(
        io.BytesIO(buffer.tobytes()),
        media_type="image/jpeg"
    )

# =========================
# FAKE TRANSLATE (test trước)
# sau này thay Ollama / Google / LLM
# =========================
def translate_text(text: str, src_lang="en", target_lang="vi"):
    return f"[{target_lang}] {text}"


# =========================
# API TRANSLATE IMAGE
# =========================


@app.post("/translate-image/")
async def translate_image(
    file: UploadFile = File(...),
    src_lang: str = Form("en"),
    target_lang: str = Form("vi"),
    model: str = Form("qwen"),
):
    try:
        contents = await file.read()

        if model == "gpt":
            service = TranslateImageService()

            image_input = io.BytesIO(contents)
            image_input.name = "image.png" 

            result = await service.translate_image(
                image_files=[image_input],
                target_lang=target_lang
            )

            return StreamingResponse(
                io.BytesIO(result),
                media_type="image/png"
            )

        np_arr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            return {"error": "invalid image"}

        # PIPELINE
        result = await process_single_image(
            image=image,
            src_lang=src_lang,
            target_lang=target_lang,
            model=model
        )

        _, buffer = cv2.imencode(".png", result)

        return StreamingResponse(
            io.BytesIO(buffer.tobytes()),
            media_type="image/png"
        )

    except Exception as e:
        import traceback
        traceback.print_exc()   # log full lỗi ra terminal
        return {"error": str(e)}



ocr_engine = ChromeLensOCR()


@app.post("/remove-text/")
async def remove_text(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        return {"error": "invalid image"}

    h, w = image.shape[:2]

    detections = detect_bubbles(MODEL_PATH, image)

    results = []

    for det in detections:
        x1, y1, x2, y2 = map(int, det[:4])

        # clamp
        x1 = max(0, min(w, x1))
        y1 = max(0, min(h, y1))
        x2 = max(0, min(w, x2))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        bubble = image[y1:y2, x1:x2]
        if bubble.size == 0:
            continue

        # =========================
        # 1. OCR (ĐỌC TEXT)
        # =========================
        text = ocr_engine(bubble)
        print("OCR:", text)

        # =========================
        # 2. XÓA TEXT
        # =========================
        processed, contour = process_bubble_preserve_gradient(bubble)

        # =========================
        # 3. GẮN TEXT LẠI (TEST)
        # =========================
        if text and text.strip():
            processed = add_text(
                processed,
                text,
                FONT_PATH,
                contour,
                text_color=(0, 0, 0)
            )

        # =========================
        # 4. GHÉP LẠI ẢNH
        # =========================
        image[y1:y2, x1:x2] = processed

        results.append({
            "bbox": [x1, y1, x2, y2],
            "text": text
        })

    # encode ảnh output
    _, buffer = cv2.imencode(".png", image)
    io_buf = io.BytesIO(buffer)

    return StreamingResponse(io_buf, media_type="image/png")

@app.post("/ocr-test/")
async def ocr_test(
    file: UploadFile = File(...),
    lang: str = Form("vi")
):
    """
    Test OCR trực tiếp từ ảnh upload
    """

    # đọc ảnh
    image = read_image(file)

    # chạy OCR
    text = run_ocr(image, lang)

    return {
        "language": lang,
        "text": text
    }