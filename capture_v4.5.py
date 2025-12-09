import fitz  # PyMuPDF
import re
import os
import io
from PIL import Image, ImageChops

# --- Helper: The Pixel Trimmer (From V6) ---
def trim_whitespace(pil_image):
    """
    Removes empty white borders from the image.
    This cleans up the "loose" margins left by the vector scan.
    """
    # Create a background to compare against (assuming white background)
    bg = Image.new(pil_image.mode, pil_image.size, (255, 255, 255))
    diff = ImageChops.difference(pil_image, bg)
    diff = ImageChops.add(diff, diff, 2.0, -100)
    bbox = diff.getbbox()
    
    if bbox:
        # Optional: Add a tiny 5px padding back so it's not too cramped
        left, upper, right, lower = bbox
        width, height = pil_image.size
        new_box = (max(0, left-5), max(0, upper-5), min(width, right+5), min(height, lower+5))
        return pil_image.crop(new_box)
    
    return pil_image # Return original if it was empty (shouldn't happen)

# --- V4 Logic ---
def is_caption(text):
    return bool(re.match(r"(?i)^\s*(fig|figure|fig\.|table)\s*\d+", text))

def is_significant_text(block):
    text = block[4].strip()
    if is_caption(text): return True
    if len(text) < 35: return False
    return True

def get_column_bounds(page, cap_rect):
    """
    Returns the scan area. 
    IMPROVEMENT: Added 'gutter_buffer' to stay away from the adjacent column's text.
    """
    page_w = page.rect.width
    cap_center = (cap_rect.x0 + cap_rect.x1) / 2
    
    gutter_buffer = 15 # Stay 15px away from the center line to avoid neighbor text
    
    # Wide Figures
    if cap_rect.width > 0.6 * page_w:
        return 0, page_w
        
    # Left Column
    if cap_center < page_w * 0.45:
        return 0, (page_w * 0.5) - gutter_buffer
        
    # Right Column
    elif cap_center > page_w * 0.55:
        return (page_w * 0.5) + gutter_buffer, page_w
        
    # Center Fallback
    return 0, page_w

def get_content_bbox(page, y_min, y_max, scan_x0, scan_x1):
    """Scan for ink (vectors/images) in the specific column."""
    x0, y0, x1, y1 = scan_x1, y_max, scan_x0, y_min
    found_content = False

    # Check Vectors
    for d in page.get_drawings():
        r = d["rect"]
        if y_min < r.y1 and r.y0 < y_max: 
            if r.x1 > scan_x0 and r.x0 < scan_x1:
                x0 = min(x0, r.x0); y0 = min(y0, r.y0); x1 = max(x1, r.x1); y1 = max(y1, r.y1)
                found_content = True

    # Check Images
    for img in page.get_images(full=True):
        for r in page.get_image_rects(img[0]):
            if y_min < r.y1 and r.y0 < y_max:
                if r.x1 > scan_x0 and r.x0 < scan_x1:
                    x0 = min(x0, r.x0); y0 = min(y0, r.y0); x1 = max(x1, r.x1); y1 = max(y1, r.y1)
                    found_content = True
    
    if found_content:
        return fitz.Rect(max(scan_x0, x0), y0, min(scan_x1, x1), y1)
    return None

def extract_figures_v4_5(pdf_path, output_folder="extracted_figures_v4_5"):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    doc = fitz.open(pdf_path)
    
    for page_num, page in enumerate(doc):
        blocks = page.get_text("blocks")
        blocks.sort(key=lambda b: b[1]) 
        
        captions = [b for b in blocks if is_caption(b[4])]

        for cap_block in captions:
            cap_rect = fitz.Rect(cap_block[:4])
            cap_text = cap_block[4]
            
            match = re.match(r"(?i)^\s*(fig|figure|fig\.|table)\s*\d+", cap_text)
            label = match.group(0).replace(".", "").replace(" ", "_").strip()
            filename_base = f"p{page_num+1}_{label}"
            
            # 1. Find Ceiling
            ceiling_y = 50 
            scan_x0, scan_x1 = get_column_bounds(page, cap_rect)

            for b in blocks:
                b_rect = fitz.Rect(b[:4])
                h_overlap = max(0, min(b_rect.x1, scan_x1) - max(b_rect.x0, scan_x0))
                if b_rect.y1 < cap_rect.y0 and h_overlap > 20:
                    if is_significant_text(b):
                         if b_rect.y1 > ceiling_y:
                            ceiling_y = b_rect.y1

            # 2. Vector Crop (The V4 Logic)
            content_box = get_content_bbox(page, ceiling_y, cap_rect.y0, scan_x0, scan_x1)
            
            final_crop = None
            if content_box:
                # Pad slightly
                final_crop = fitz.Rect(content_box.x0 - 5, content_box.y0 - 5, 
                                       content_box.x1 + 5, content_box.y1 + 5)
            else:
                # Fallback
                print(f"[{label}] No vectors found. Using text gap fallback.")
                final_crop = fitz.Rect(scan_x0, ceiling_y, scan_x1, cap_rect.y0)

            # 3. Capture & Post-Process Trim (The New Step)
            if final_crop.height > 10:
                # A. Capture raw image from PDF
                pix = page.get_pixmap(clip=final_crop, dpi=300)
                
                # B. Convert to PIL Image
                img_data = pix.tobytes("png")
                pil_image = Image.open(io.BytesIO(img_data))
                
                # C. Apply Pixel Trim (Removes the extra white margins)
                cleaned_image = trim_whitespace(pil_image)
                
                # Save
                cleaned_image.save(f"{output_folder}/{filename_base}.png")
                
                # with open(f"{output_folder}/{filename_base}.txt", "w", encoding="utf-8") as f:
                #     f.write(cap_text)
                print(f"Saved cleaned figure: {filename_base}")

extract_figures_v4_5("downloaded_pdfs/2405.11375.pdf")