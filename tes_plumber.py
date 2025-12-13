import pdfplumber
import os
from pdf2image import convert_from_path

# --- CONFIG ---
PDF_PATH = "2504.01914v2.pdf"  # <--- CHANGE THIS to your PDF path
OUTPUT_DIR = "output_plumber"

def test_plumber():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"Testing pdfplumber on {PDF_PATH}...")
    
    with pdfplumber.open(PDF_PATH) as pdf:
        count = 0
        for i, page in enumerate(pdf.pages):
            # Find image objects
            images = page.images
            print(f"Page {i+1}: Found {len(images)} image objects.")
            
            for j, img in enumerate(images):
                # Filter tiny junk (logos, lines)
                if float(img['width']) < 100 or float(img['height']) < 100:
                    continue
                
                # Get coordinates
                bbox = (img['x0'], img['top'], img['x1'], img['bottom'])
                
                # Crop high-res visual
                try:
                    cropped = page.within_bbox(bbox).to_image(resolution=200)
                    save_path = os.path.join(OUTPUT_DIR, f"p{i+1}_img{j+1}.png")
                    cropped.save(save_path)
                    print(f"  -> Saved {save_path}")
                    count += 1
                except Exception as e:
                    print(f"  -> Error cropping: {e}")

    print(f"\nDone. Extracted {count} images to {OUTPUT_DIR}/")

if __name__ == "__main__":
    test_plumber()