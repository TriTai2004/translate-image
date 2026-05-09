from PIL import Image, ImageDraw, ImageFont
import numpy as np
import textwrap
import cv2
import math
import os

# =========================
# CONFIG
# =========================
_font_cache = {}

MIN_FONT_SIZE = 10
MAX_FONT_SIZE = 60
PADDING_RATIO = 0.08  # giảm padding để chữ fit hơn

# =========================
# FONT LIST
# =========================
FONT_PATHS_CJK = [
    "fonts/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
]

FONT_PATHS_LATIN = [
    "fonts/animeace.ttf",
    "fonts/Yuki-CrashLandingBB.ttf",
    "fonts/Yuki-Burubu.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

FONT_PATHS_KOREAN = [
    "fonts/NotoSansKR-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSansKR-Regular.otf",
    "C:/Windows/Fonts/malgun.ttf",
]

# =========================
# LANGUAGE DETECT
# =========================
def detect_lang(text):
    for ch in text:
        if '\u4e00' <= ch <= '\u9fff':
            return "zh"
        if '\u3040' <= ch <= '\u30ff':
            return "ja"
        if '\uac00' <= ch <= '\ud7af':  
            return "ko"
    return "vi"

# =========================
# PICK FONT
# =========================
def pick_font_path(text):
    lang = detect_lang(text)

    if lang == "ko":
        paths = FONT_PATHS_KOREAN
    elif lang in ["ja", "zh"]:
        paths = FONT_PATHS_CJK
    else:
        paths = FONT_PATHS_LATIN

    for p in paths:
        if os.path.exists(p):
            return p

    return None

# =========================
# FONT CACHE
# =========================
def get_cached_font(font_path, size):
    key = (font_path, size)

    if key not in _font_cache:
        try:
            if font_path:
                _font_cache[key] = ImageFont.truetype(font_path, size=size)
            else:
                raise Exception()
        except:
            _font_cache[key] = ImageFont.load_default()

    return _font_cache[key]

# =========================
# SMART WRAP (pixel-based)
# =========================
def smart_wrap_text(text, font, max_width):
    if not text:
        return text

    lang = detect_lang(text)
    lines = []
    current = ""

    # CJK → từng ký tự
    if lang in ["ja", "zh"]:
        for ch in text:
            test = current + ch
            if font.getlength(test) <= max_width:
                current = test
            else:
                if current:
                    lines.append(current)
                current = ch
        if current:
            lines.append(current)
        return "\n".join(lines)

    # Latin → theo từ
    words = text.split(" ")
    for word in words:
        test = word if not current else current + " " + word

        if font.getlength(test) <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return "\n".join(lines)

# =========================
# FONT SIZE
# =========================
def calculate_optimal_font_size(text, w, h, font_path):
    font_path = pick_font_path(text)

    usable_w = int(w * (1 - 2 * PADDING_RATIO))
    usable_h = int(h * (1 - 2 * PADDING_RATIO))

    if usable_w <= 0 or usable_h <= 0:
        return MIN_FONT_SIZE, MIN_FONT_SIZE, text, get_cached_font(font_path, MIN_FONT_SIZE)

    bubble_area = usable_w * usable_h
    char_count = max(len(text), 1)

    estimated_size = int(math.sqrt(bubble_area / (char_count * 0.8)))
    font_size = max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, estimated_size))

    best_size = MIN_FONT_SIZE
    best_wrapped = text

    for size in range(font_size, MIN_FONT_SIZE - 1, -2):
        font = get_cached_font(font_path, size)
        line_height = int(size * 1.25)

        wrapped = smart_wrap_text(text, font, usable_w)
        lines = wrapped.split("\n")

        total_height = len(lines) * line_height

        if total_height <= usable_h:
            fits = True
            for line in lines:
                if font.getlength(line) > usable_w:
                    fits = False
                    break

            if fits:
                best_size = size
                best_wrapped = wrapped
                break

    return best_size, int(best_size * 1.25), best_wrapped, get_cached_font(font_path, best_size)

# =========================
# DRAW TEXT
# =========================
def add_text(image, text, font_path, bubble_contour, text_color=(0, 0, 0)):

    if not text or not text.strip():
        return image

    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    x, y, w, h = cv2.boundingRect(bubble_contour)

    font_size, line_height, wrapped_text, font = calculate_optimal_font_size(
        text, w, h, font_path
    )

    lines = wrapped_text.split("\n")
    total_height = len(lines) * line_height

    text_y = y + (h - total_height) // 2

    for line in lines:
        text_width = font.getlength(line)
        text_x = x + (w - text_width) // 2

        # ✨ stroke cho đẹp
        draw.text(
            (text_x, text_y),
            line,
            font=font,
            fill=text_color,
            stroke_width=2,
            stroke_fill=(255, 255, 255)
        )

        text_y += line_height

    image[:, :, :] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    return image