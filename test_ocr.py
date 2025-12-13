import easyocr
import os
import random
import torch
import cv2
import matplotlib.pyplot as plt

# --- CONFIG ---
IMAGE_DIR = "data/images_63"  # Points to your existing images
USE_GPU = torch.cuda.is_available()

def test_ocr():
    print(f"--- Initializing EasyOCR (GPU: {USE_GPU}) ---")
    reader = easyocr.Reader(['en'], gpu=USE_GPU)
    
    # 1. Get a random image from your folder
    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Folder {IMAGE_DIR} not found.")
        return

    images = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.png', '.jpg'))]
    if not images:
        print("No images found to test!")
        return
        
    # Pick a random one to test
    filename = random.choice(images)
    image_path = os.path.join(IMAGE_DIR, filename)
    
    print(f"\nTesting on: {filename}")
    
    # 2. Run OCR
    # detail=1 gives us coordinates so we can draw boxes
    results = reader.readtext(image_path, detail=1) 
    
    # 3. Print Results
    print(f"\n--- Detected Text ({len(results)} items) ---")
    raw_text_list = []
    for (bbox, text, prob) in results:
        # Filter low confidence garbage
        if prob > 0.3: 
            print(f"  [{prob:.2f}] '{text}'")
            raw_text_list.append(text)
    
    combined_text = ", ".join(raw_text_list)
    print(f"\n--- Combined Context String ---")
    print(combined_text)

    # 4. (Optional) Visualize
    # This will open a window showing where the text was found
    img = cv2.imread(image_path)
    for (bbox, text, prob) in results:
        if prob > 0.3:
            (tl, tr, br, bl) = bbox
            tl = (int(tl[0]), int(tl[1]))
            br = (int(br[0]), int(br[1]))
            cv2.rectangle(img, tl, br, (0, 255, 0), 2)
            cv2.putText(img, text, (tl[0], tl[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Save debug image
    cv2.imwrite("ocr_debug_result.jpg", img)
    print("\nSaved visualization to 'ocr_debug_result.jpg'")

if __name__ == "__main__":
    test_ocr()