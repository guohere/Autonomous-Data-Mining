import fitz  # PyMuPDF
import re
import os
import io
from PIL import Image, ImageChops

# --- 1. The Trimmer (Now with Padding) ---
def trim_whitespace(pil_image, padding=10):
    """
    1. Detects exact ink boundaries.
    2. Crops the image.
    3. Adds 'padding' (white border) so content isn't touching the edge.
    """
    # Create background to compare (white)
    bg = Image.new(pil_image.mode, pil_image.size, (255, 255, 255))
    diff = ImageChops.difference(pil_image, bg)
    diff = ImageChops.add(diff, diff, 2.0, -100)
    bbox = diff.getbbox()
    
    if bbox:
        left, upper, right, lower = bbox
        
        # Add Padding (but don't go outside original image dimensions)
        width, height = pil_image.size
        new_left = max(0, left - padding)
        new_upper = max(0, upper - padding)
        new_right = min(width, right + padding)
        new_lower = min(height, lower + padding)
        
        return pil_image.crop((new_left, new_upper, new_right, new_lower))
    
    return pil_image # Return original if empty

# --- 2. Helper Functions ---
def is_caption(text):
    return bool(re.match(r"(?i)^\s*(fig|figure|fig\.|table)\s*\d+", text))

def is_significant_text(block):
    text = block[4].strip()
    if is_caption(text): return True
    if len(text) < 35: return False
    return True

def get_column_bounds(page, cap_rect):
    """Returns scan area with a gutter buffer to avoid neighbor text."""
    page_w = page.rect.width
    cap_center = (cap_rect.x0 + cap_rect.x1) / 2
    gutter_buffer = 15 
    
    if cap_rect.width > 0.6 * page_w: return 0, page_w # Full Width
    if cap_center < page_w * 0.45: return 0, (page_w * 0.5) - gutter_buffer # Left
    elif cap_center > page_w * 0.55: return (page_w * 0.5) + gutter_buffer, page_w # Right
    return 0, page_w

def get_content_bbox(page, y_min, y_max, scan_x0, scan_x1):
    """Finds the bounding box of vectors/images."""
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

# --- 3. Main Extraction Logic (V4.6) ---
def extract_figures_v4_6(pdf_path, output_folder="extracted_figures_v4_6"):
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
            
            # A. Find Ceiling
            ceiling_y = 50 
            scan_x0, scan_x1 = get_column_bounds(page, cap_rect)

            for b in blocks:
                b_rect = fitz.Rect(b[:4])
                h_overlap = max(0, min(b_rect.x1, scan_x1) - max(b_rect.x0, scan_x0))
                # Must be above caption and significant
                if b_rect.y1 < cap_rect.y0 and h_overlap > 20:
                    if is_significant_text(b):
                         if b_rect.y1 > ceiling_y:
                            ceiling_y = b_rect.y1

            # B. Get Drawing Box
            content_box = get_content_bbox(page, ceiling_y, cap_rect.y0, scan_x0, scan_x1)
            
            final_crop = None
            if content_box:
                # --- KEY IMPROVEMENT: EXPAND THE CAPTURE ---
                # We expand the box outwards by 30px to catch axis labels (text) 
                # that sit outside the vector lines.
                # We clamp it so we don't cross into the text above or the caption below.
                
                expansion = 30 # px
                
                final_crop = fitz.Rect(
                    content_box.x0 - expansion, 
                    max(ceiling_y, content_box.y0 - expansion), 
                    content_box.x1 + expansion, 
                    min(cap_rect.y0, content_box.y1 + expansion)
                )
            else:
                # Fallback
                print(f"[{label}] No vectors. Using fallback.")
                final_crop = fitz.Rect(scan_x0, ceiling_y, scan_x1, cap_rect.y0)

            # C. Capture & Trim
            if final_crop.height > 10:
                pix = page.get_pixmap(clip=final_crop, dpi=300)
                pil_image = Image.open(io.BytesIO(pix.tobytes("png")))
                
                # --- KEY IMPROVEMENT: TRIM WITH PADDING ---
                # Remove the extra whitespace we just grabbed, but keep 10px breathing room
                cleaned_image = trim_whitespace(pil_image, padding=10)
                
                cleaned_image.save(f"{output_folder}/{filename_base}.png")
                
                with open(f"{output_folder}/{filename_base}.txt", "w", encoding="utf-8") as f:
                    f.write(cap_text)
                print(f"Saved {filename_base} (Cleaned)")

extract_figures_v4_6("downloaded_pdfs/2405.11375.pdf")