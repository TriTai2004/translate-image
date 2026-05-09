# app/core/ocr_config.py

from paddleocr import PaddleOCR

# =========================
# Mapping ngôn ngữ user  PaddleOCR
# =========================
LANGUAGE_MAP = {
    "vi": "en",
    "en": "en",
    "ja": "japan",
    "jp": "japan",
    "zh": "ch",
    "cn": "ch",
    "ko": "korean"
}

# =========================
# Cache OCR models
# =========================
_OCR_MODELS = {}


def get_ocr_model(lang: str):
    """
    Lấy OCR model theo ngôn ngữ (có cache)
    """
    lang = lang.lower()

    paddle_lang = LANGUAGE_MAP.get(lang, "en")

    if paddle_lang not in _OCR_MODELS:
        print(f" Loading PaddleOCR model: {paddle_lang}")
        _OCR_MODELS[paddle_lang] = PaddleOCR(
            use_angle_cls=True,
            lang=paddle_lang
        )

    return _OCR_MODELS[paddle_lang]


def run_ocr(image, lang: str):
    ocr = get_ocr_model(lang)

    try:
        result = ocr.ocr(image, cls=True)
    except Exception as e:
        print(f"[OCR ERROR] {e}")
        return ""

    # FIX crash
    if not result or not result[0]:
        return ""

    texts = []

    for line in result[0]:
        # line có thể None hoặc sai format
        if not line or len(line) < 2:
            continue

        try:
            box, (text, score) = line
        except Exception:
            continue

        # lọc text rác
        if text and score and score > 0.5:
            texts.append(text.strip())

    return " ".join(texts)