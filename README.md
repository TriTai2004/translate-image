# Manga Translator

Ung dung web dung FastAPI de:

- phat hien vung bong bong thoai trong anh
- OCR noi dung trong bong bong
- dich sang ngon ngu muc tieu
- ve lai van ban len anh va tra ve anh ket qua

Giao dien web cho phep tai anh len, chon ngon ngu nguon, ngon ngu dich va model dich.

## Tinh nang

- Upload anh JPG/PNG bang giao dien web
- Detect bong bong thoai bang model YOLO
- OCR chu trong anh
- Dich van ban bang:
  - `qwen` qua Ollama
  - `gemma`
  - `gpt` voi OpenAI image edit
- Tra ve anh da dich va ho tro tai xuong

## Cong nghe

- FastAPI
- OpenCV
- Ultralytics YOLO
- Manga OCR / OCR engine khac trong `app/services/ocr`
- OpenAI API cho che do `gpt`
- Frontend thuan HTML/CSS/JavaScript

## Cau truc thu muc

- `app/` - ma nguon backend
- `static/` - CSS, JavaScript
- `template/` - giao dien HTML
- `model/` - file model YOLO va cac file training
- `dataset/` - du lieu mau / du lieu train

## Yeu cau

- Python 3.10+ khuyen nghi
- `pip`
- `git`
- Neu dung che do `gpt`: can `OPENAI_API_KEY`
- Neu dung che do `qwen` hoac `gemma`: can dich vu/model tuong ung tren may cua ban

## Cai dat

1. Tao moi truong ao:

```bash
python -m venv .venv
```

2. Kich hoat moi truong ao:

```bash
.venv\Scripts\activate
```

3. Cai dependencies:

```bash
pip install -r requirements.txt
```

4. Tao file `.env` o thu muc goc va them:

```env
OPENAI_API_KEY=your_openai_api_key
```

## Chay ung dung

Chay server FastAPI:

```bash
uvicorn app.main:app --reload
```

Sau do mo trinh duyet tai:

```bash
http://127.0.0.1:8000
```

## Cach dung

1. Mo trang web.
2. Chon anh can dich.
3. Chon ngon ngu nguon va ngon ngu dich.
4. Chon model dich.
5. Bam `Translate`.
6. Tai anh ket qua neu can.

## API chinh

- `POST /translate-image/` - dich anh va tra ve anh da xu ly
- `POST /detect-bubbles/` - phat hien bong bong thoai
- `POST /ocr-test/` - test OCR tren anh
- `POST /remove-text/` - xoa/khoi phuc text trong anh

## Luu y

- File `model/best.pt` dang duoc backend dung truc tiep de detect bong bong thoai.
- Thu muc `model/runs/` va cac file cache huan luyen khong nen dua len GitHub.
- Neu ban muon, minh co the tiep tuc viet them `LICENSE`, `CONTRIBUTING.md`, hoac chinh README thanh ban chuyen nghiep hon cho GitHub.
