import easyocr
import os
import torch

class OCRAgent:
    def __init__(self):
        print(f"[OCR] Initializing EasyOCR (GPU: {torch.cuda.is_available()})...")
        # 'en' for English. gpu=True makes it lightning fast.
        self.reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)

    def extract_text(self, image_path):
        if not os.path.exists(image_path):
            return ""
        
        try:
            # detail=0 returns just the list of strings found
            result = self.reader.readtext(image_path, detail=0)
            
            # Join into a single context string
            # e.g., "q0 H CNOT q1 Measure"
            return ", ".join(result)
        except Exception as e:
            print(f"[OCR Error] {e}")
            return ""