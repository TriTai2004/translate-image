from manga_ocr import MangaOcr
import numpy as np
from PIL import Image

class MangaOCREngine:
    def __init__(self):
        self.model = MangaOcr()

    def __call__(self, image):
        # image = numpy array (BGR)
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        text = self.model(image)
        return text