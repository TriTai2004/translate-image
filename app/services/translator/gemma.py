import requests
import asyncio
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "translategemma:latest"

LANGUAGE_NAME_MAP = {
    "vi": "Vietnamese",
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean"
}


def _translate_sync_batch(texts: list[str], src_lang, target_lang) -> list[str]:
    src_name = LANGUAGE_NAME_MAP.get(src_lang, src_lang)
    tgt_name = LANGUAGE_NAME_MAP.get(target_lang, target_lang)

    print(f"texts: {texts}")

    if not texts:
        return []

    results = []

    for text in texts:
        prompt = f"""You are a professional {src_name} ({src_lang}) to {tgt_name} ({target_lang}) translator. Your goal is to accurately convey the meaning and nuances of the original {src_name} text while adhering to {tgt_name} grammar, vocabulary, and cultural sensitivities.
        Produce only the {tgt_name} translation, without any additional explanations or commentary. Please translate the following {src_name} text into {tgt_name}:


        {text}"""

        try:
            res = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0}
                },
                timeout=300
            )

            res.raise_for_status()
            output = res.json().get("response", "").strip()

            results.append(output if output else text)

        except requests.RequestException as e:
            print(f"[Translate Error] {e}")
            results.append(text)

    return results
# =========================
# ASYNC WRAPPER (ĐÚNG)
# =========================
async def translate_batch_gemma(texts: list[str],src_lang, target_lang) -> list[str]:
    return await asyncio.to_thread(
        _translate_sync_batch,
        texts,
        src_lang,
        target_lang
    )