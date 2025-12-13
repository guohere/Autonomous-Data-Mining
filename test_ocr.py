from src.ocr_agent import OCRAgent

agent = OCRAgent()
# Path to that tricky circuit image you just tested
image_path = "data/images_63/2401.01392_p5_fig6.png" 

print(f"--- PaddleOCR Result ---")
print(agent.extract_text(image_path))