import base64
import asyncio
from openai import OpenAI
from app.config import OPENAI_API_KEY

LANGUAGE_NAME_MAP = {
    "vi": "Vietnamese",
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean"
}

class TranslateImageService:
    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    async def translate_image(self, image_files: list, target_lang: str):

        lang_name = LANGUAGE_NAME_MAP.get(target_lang, target_lang)

        prompt = f"""
            You are an AI specialized in image text translation and editing.

            Your task:
            - Read all text inside the provided image (including speech bubbles, captions, signs).
            - Translate the text into {lang_name}.

            STRICT RULES (VERY IMPORTANT):
            1. DO NOT change the layout, structure, composition, or visual elements of the image.
            2. DO NOT modify characters, colors, shapes, background, or any graphical details.
            3. ONLY replace the original text with translated text.
            4. Keep the translated text inside the EXACT same positions as the original text (speech bubbles, boxes, etc.).
            5. Preserve line breaks and approximate text length to match the original layout.
            6. Maintain the tone, humor, and meaning exactly as the original.
            7. Do NOT add or remove any content.
            8. Do NOT summarize.
            9. Do NOT explain anything.
            10. Output must be a fully edited image with translated text embedded.

            Translation requirements:
            - Natural {lang_name}
            - Keep informal tone if present
            - Keep character personality in dialogue

            If text is unclear:
            - Infer carefully from context
            - Do not hallucinate unrelated content

            Final output:
            - Return ONLY the edited image with translated text.
            - No additional commentary.
        """

        try:
            result = await asyncio.to_thread(
                self.client.images.edit,        
                model="gpt-image-1.5",            
                image=image_files[0],             
                prompt=prompt,
            )

            print(f"gpt result: {result}")

            image_base64 = result.data[0].b64_json
            image_bytes = base64.b64decode(image_base64)

            return image_bytes

        except Exception as e:
            raise RuntimeError(f"Image translation failed: {str(e)}")