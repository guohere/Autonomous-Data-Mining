from ultralytics import YOLO
import cv2
import numpy as np
import pypdfium2 as pdfium  # <--- NEW LIBRARY (No Poppler needed)
import os

# --- CONFIG ---
# Ensure this matches the file you downloaded
MODEL_FILE = "yolov8m-doclaynet.pt" 
PDF_PATH = "2401.01392.pdf" 
OUTPUT_DIR = "output_yolo"

def test_yolo():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print(f"Loading YOLOv8 from local file: {MODEL_FILE}...")
    try:
        model = YOLO(MODEL_FILE)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Check classes (Debug)
    # DocLayNet usually uses: 'Text', 'Title', 'Picture', 'Figure', 'Table', 'List'
    target_labels = ['Picture', 'Figure', 'Image'] 
    print(f"Model classes: {model.names}")

    print(f"Converting PDF {PDF_PATH} to images...")
    
    # --- NEW: Using pypdfium2 instead of pdf2image ---
    try:
        pdf = pdfium.PdfDocument(PDF_PATH)
        # scale=3 is roughly equivalent to 200-250 DPI
        pages = [page.render(scale=3).to_pil() for page in pdf]
    except Exception as e:
        print(f"Error converting PDF: {e}")
        return
    # -------------------------------------------------

    count = 0
    for i, page_pil in enumerate(pages):
        # Convert PIL to CV2 (BGR)
        img_np = cv2.cvtColor(np.array(page_pil), cv2.COLOR_RGB2BGR)
        
        # Run AI Detection
        # conf=0.25 is standard. You can lower it to 0.15 if it misses things.
        results = model(img_np, verbose=False, conf=0.25)
        
        found_on_page = 0
        for result in results:
            boxes = result.boxes.data.cpu().numpy()
            
            for box in boxes:
                x1, y1, x2, y2, conf, cls = box
                label = model.names[int(cls)]
                
                # Check if this detection is a Figure
                if label in target_labels:
                    count += 1
                    found_on_page += 1
                    
                    # Crop logic with boundary checks
                    h, w, _ = img_np.shape
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(w, int(x2)), min(h, int(y2))
                    
                    crop = img_np[y1:y2, x1:x2]
                    
                    save_path = os.path.join(OUTPUT_DIR, f"p{i+1}_yolo_{count}.png")
                    cv2.imwrite(save_path, crop)
                    
                    # Draw green box on the debug image
                    cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img_np, f"{label} {conf:.2f}", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        print(f"Page {i+1}: Found {found_on_page} figures.")
        
        # Save full page debug (shows what YOLO saw)
        debug_path = os.path.join(OUTPUT_DIR, f"debug_page_{i+1}.jpg")
        cv2.imwrite(debug_path, img_np)

    print(f"\nDone. Extracted {count} figures to {OUTPUT_DIR}/")

if __name__ == "__main__":
    test_yolo()