import os
import math
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

# Config
IMAGE_DIR = "data/images_63"
OUTPUT_FILE = "quality_check_mosaic.jpg"
IMAGES_PER_ROW = 10

def create_mosaic():
    # Get all png files
    files = [f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')]
    files.sort() # Sort by name to keep papers together
    
    total_images = len(files)
    if total_images == 0:
        print("No images found.")
        return

    print(f"Creating mosaic for {total_images} images...")
    
    # Calculate grid size
    rows = math.ceil(total_images / IMAGES_PER_ROW)
    
    # Create a large blank canvas (assuming ~200x200 thumbnails)
    thumb_size = 200
    canvas_w = IMAGES_PER_ROW * thumb_size
    canvas_h = rows * thumb_size
    mosaic = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    
    for i, filename in enumerate(tqdm(files)):
        try:
            img_path = os.path.join(IMAGE_DIR, filename)
            img = Image.open(img_path)
            img.thumbnail((thumb_size, thumb_size))
            
            x = (i % IMAGES_PER_ROW) * thumb_size
            y = (i // IMAGES_PER_ROW) * thumb_size
            
            # Paste image onto canvas
            mosaic.paste(img, (x, y))
        except:
            pass

    print(f"Saving mosaic to {OUTPUT_FILE}...")
    mosaic.save(OUTPUT_FILE, quality=80)
    print("Done! Open the image to scan for false positives.")

if __name__ == "__main__":
    create_mosaic()