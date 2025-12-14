from paddleocr import PaddleOCR
import os
import logging

# Suppress Paddle's noisy debug logs
logging.getLogger("ppocr").setLevel(logging.ERROR)

class OCRAgent:
    def __init__(self):
        print("[OCR] Initializing PaddleOCR (Superior Mode)...")
        # use_angle_cls=True helps if the text is rotated (common in diagrams)
        # lang='en' is standard, but Paddle supports 80+ languages
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=True,  # Replaces use_angle_cls
            lang='en',
            device='cpu')

    def extract_text(self, image_path):
        if not os.path.exists(image_path):
            return ""
        
        try:
            # PaddleOCR returns a nested list: [ [ [box], (text, conf) ], ... ]
            result = self.ocr.ocr(image_path, cls=True)
            
            # Safety check: sometimes it returns None if no text found
            if not result or result[0] is None:
                return ""

            # Extract just the text strings with high confidence
            detected_texts = []
            for line in result[0]:
                text = line[1][0]
                confidence = line[1][1]
                
                # Filter out low-confidence noise
                if confidence > 0.6:
                    detected_texts.append(text)
            
            # Join them
            full_text = ", ".join(detected_texts)
            return full_text

        except Exception as e:
            print(f"[OCR Error] {e}")
            return ""