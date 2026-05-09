import requests
import asyncio
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b"

LANGUAGE_NAME_MAP = {
    "vi": "Vietnamese",
    "en": "English",
    "ja": "Japanese",
    "jp": "Japanese",
    "zh": "Chinese",
    "cn": "Chinese",
    "ko": "Korean"
}


def _translate_sync_batch(texts: list[str], target_lang) -> list[str]:
    """
    Sync batch translation (run in thread)
    """
    lang_name = LANGUAGE_NAME_MAP.get(target_lang, target_lang)
    print(f"text orc: {texts}")
    print(f"Target name: {lang_name}")

    if not texts:
        return []

    prompt = f"""
        You are an expert translator.

        TASK:
        Translate each text into {lang_name}.

        TRANSLATION RULES:
        - Translate by meaning, not word-by-word
        - Make it natural and fluent in {lang_name}
        - Preserve tone (casual, formal, emotional)
        - Keep names and proper nouns unchanged
        - Adapt expressions to natural equivalents
        - If text is short or unclear, infer best natural meaning

        FORMAT RULES:
        - EXACTLY one output per input
        - KEEP order unchanged
        - DO NOT merge or split

        STRICT OUTPUT:
        - Return ONLY valid JSON array of strings
        - NO explanation
        - NO markdown
        - NEVER break JSON format

        INPUT:
        {json.dumps(texts, ensure_ascii=False)}

        OUTPUT:
        """

    try:
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=300
        )

        res.raise_for_status()
        data = res.json()

        output = data.get("response", "").strip()

        # =========================
        # SAFE PARSE JSON
        # =========================
        try:
            result = json.loads(output)

            if isinstance(result, list):
                return [str(x).strip() for x in result]

        except Exception:
            pass

        # fallback nếu AI không trả JSON chuẩn
        return [x.strip() for x in output.split("\n") if x.strip()]

    except requests.RequestException as e:
        print(f"[Translate Error] {e}")
        return []


# =========================
# ASYNC WRAPPER (ĐÚNG)
# =========================
async def translate_batch_ollama(texts: list[str], target_lang) -> list[str]:
    return await asyncio.to_thread(
        _translate_sync_batch,
        texts,
        target_lang
    )