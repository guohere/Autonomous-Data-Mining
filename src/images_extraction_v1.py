import fitz  # PyMuPDF
import os
import re
import requests
import io
from typing import List, Dict
from PIL import Image, ImageChops  # Required for V4.6 Trimming

# ==========================================
# 1. HELPER FUNCTIONS (V4.6 Logic)
# ==========================================

def trim_whitespace(pil_image, padding=10):
    """
    Removes empty white borders from the image with safety padding.
    """
    bg = Image.new(pil_image.mode, pil_image.size, (255, 255, 255))
    diff = ImageChops.difference(pil_image, bg)
    diff = ImageChops.add(diff, diff, 2.0, -100)
    bbox = diff.getbbox()
    
    if bbox:
        left, upper, right, lower = bbox
        width, height = pil_image.size
        # Add Padding (but clamp to original size)
        new_left = max(0, left - padding)
        new_upper = max(0, upper - padding)
        new_right = min(width, right + padding)
        new_lower = min(height, lower + padding)
        return pil_image.crop((new_left, new_upper, new_right, new_lower))
    
    return pil_image # Return original if empty

def is_caption(text):
    """Check if text looks like a Figure/Table caption."""
    return bool(re.match(r"(?i)^\s*(fig|figure|fig\.|table)\s*\d+", text))

def is_significant_text(block):
    """Filter out noise (axis labels) vs real text (paragraphs/captions)."""
    text = block[4].strip()
    if is_caption(text): return True
    if len(text) < 35: return False # Ignore short labels like "0.5" or "Energy"
    return True

# ==========================================
# 2. PARSER CLASS (V4.6 Integrated)
# ==========================================

class QuantumPaperParser:
    def __init__(self, pdf_path: str, base_output_folder: str = "extracted_data"):
        self.pdf_path = pdf_path
        self.filename = os.path.basename(pdf_path).replace(".pdf", "")
        self.output_folder = os.path.join(base_output_folder, self.filename)
        
        try:
            self.doc = fitz.open(self.pdf_path)
        except Exception as e:
            raise ValueError(f"Could not open PDF {pdf_path}: {e}")

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def get_column_bounds(self, page, cap_rect):
        """
        Determines the scan area (Left/Right/Full) based on caption position.
        """
        page_w = page.rect.width
        cap_center = (cap_rect.x0 + cap_rect.x1) / 2
        gutter_buffer = 15 # Safety buffer from the center line
        
        # 1. Wide Figures (Caption spans > 60% of page)
        if cap_rect.width > 0.6 * page_w:
            return 0, page_w
            
        # 2. Left Column
        if cap_center < page_w * 0.45:
            return 0, (page_w * 0.5) - gutter_buffer
            
        # 3. Right Column
        elif cap_center > page_w * 0.55:
            return (page_w * 0.5) + gutter_buffer, page_w
            
        # 4. Fallback (Center)
        return 0, page_w

    def get_content_bbox(self, page, y_min, y_max, scan_x0, scan_x1):
        """
        Scans for 'Ink' (Vectors & Images) inside the column bounds.
        """
        x0, y0, x1, y1 = scan_x1, y_max, scan_x0, y_min
        found_content = False

        # Check Vector Drawings
        for d in page.get_drawings():
            r = d["rect"]
            if y_min < r.y1 and r.y0 < y_max: 
                if r.x1 > scan_x0 and r.x0 < scan_x1:
                    x0 = min(x0, r.x0); y0 = min(y0, r.y0); x1 = max(x1, r.x1); y1 = max(y1, r.y1)
                    found_content = True

        # Check Embedded Images
        for img in page.get_images(full=True):
            for r in page.get_image_rects(img[0]):
                if y_min < r.y1 and r.y0 < y_max:
                    if r.x1 > scan_x0 and r.x0 < scan_x1:
                        x0 = min(x0, r.x0); y0 = min(y0, r.y0); x1 = max(x1, r.x1); y1 = max(y1, r.y1)
                        found_content = True
        
        if found_content:
            return fitz.Rect(max(scan_x0, x0), y0, min(scan_x1, x1), y1)
        return None

    def extract_figures_v4_6(self):
        """
        The Robust Extraction Pipeline (V4.6).
        """
        print(f"[Processing] V4.6 Extraction for {self.filename}...")
        extracted_data = []

        for page_index in range(len(self.doc)):
            page = self.doc.load_page(page_index)
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: b[1]) # Sort vertically
            
            # Find Captions
            captions = [b for b in blocks if is_caption(b[4])]

            for i, cap_block in enumerate(captions):
                cap_rect = fitz.Rect(cap_block[:4])
                cap_text = cap_block[4].strip()
                
                # Create nice filename from caption (e.g., "p3_FIG_1")
                match = re.match(r"(?i)^\s*(fig|figure|fig\.|table)\s*\d+", cap_text)
                label = match.group(0).replace(".", "").replace(" ", "_").strip() if match else f"fig_{i}"
                filename_base = f"{self.filename}_p{page_index+1}_{label}"

                # --- STEP 1: Determine Search Column ---
                scan_x0, scan_x1 = self.get_column_bounds(page, cap_rect)

                # --- STEP 2: Find Ceiling (Text above) ---
                ceiling_y = 50 # Default top margin
                for b in blocks:
                    b_rect = fitz.Rect(b[:4])
                    # Horizontal Overlap Check
                    h_overlap = max(0, min(b_rect.x1, scan_x1) - max(b_rect.x0, scan_x0))
                    
                    # Must be strictly above caption AND significant text
                    if b_rect.y1 < cap_rect.y0 and h_overlap > 20:
                        if is_significant_text(b):
                             if b_rect.y1 > ceiling_y:
                                ceiling_y = b_rect.y1

                # --- STEP 3: Find Vector/Image Content ---
                content_box = self.get_content_bbox(page, ceiling_y, cap_rect.y0, scan_x0, scan_x1)
                
                final_crop = None
                if content_box:
                    # EXPAND capture box by 30px to catch axis labels outside the vector lines
                    expansion = 30
                    final_crop = fitz.Rect(
                        content_box.x0 - expansion, 
                        max(ceiling_y, content_box.y0 - expansion), 
                        content_box.x1 + expansion, 
                        min(cap_rect.y0, content_box.y1 + expansion)
                    )
                else:
                    # Fallback if no vectors found (rare, but happens with bitmap-only PDFs)
                    print(f"  [Fallback] No vectors found for {label}. Using gap strategy.")
                    final_crop = fitz.Rect(scan_x0, ceiling_y, scan_x1, cap_rect.y0)

                # --- STEP 4: Render, Trim & Save ---
                if final_crop.height > 10:
                    # Render High-Res (300 DPI equivalent)
                    pix = page.get_pixmap(clip=final_crop, dpi=300)
                    
                    # Convert to PIL for trimming
                    img_data = pix.tobytes("png")
                    pil_image = Image.open(io.BytesIO(img_data))
                    
                    # AUTO-TRIM with Padding
                    cleaned_image = trim_whitespace(pil_image, padding=10)
                    
                    # Save Image
                    image_filename = f"{filename_base}.png"
                    save_path = os.path.join(self.output_folder, image_filename)
                    cleaned_image.save(save_path)
                    
                    # Save Caption Text
                    # text_filename = f"{filename_base}.txt"
                    # with open(os.path.join(self.output_folder, text_filename), "w", encoding="utf-8") as f:
                    #     f.write(cap_text)

                    extracted_data.append({
                        "image_filename": image_filename,
                        "caption_text": cap_text,
                        "page": page_index + 1,
                        "file_path": save_path
                    })
                    print(f"  [Saved] {filename_base} (Size: {cleaned_image.size})")

        return extracted_data

    def close(self):
        self.doc.close()

# ==========================================
# 3. UTILS: DOWNLOAD & LOAD PAPERS
# ==========================================

def load_arxiv_papers(file_path):
    paper_list = []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                clean_line = line.strip()
                if clean_line:
                    paper_list.append(clean_line)
        return paper_list
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return []

def download_arxiv_paper(arxiv_id: str, save_folder: str = "downloaded_pdfs") -> str:
    clean_id = arxiv_id.replace("arXiv:", "").strip()
    pdf_url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    if not os.path.exists(save_folder): os.makedirs(save_folder)
    save_path = os.path.join(save_folder, f"{clean_id}.pdf")
    
    if os.path.exists(save_path):
        print(f"[Info] {clean_id} already exists. Skipping download.")
        return save_path

    print(f"[Download] Downloading {clean_id}...")
    try:
        response = requests.get(pdf_url, stream=True)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return save_path
    except Exception as e:
        print(f"[Error] Failed to download {clean_id}: {e}")
        return None

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # --- CONFIGURATION ---
    # You can change the list source here
    ARXIV_PAPERS = load_arxiv_papers("paper_list_63.txt") 
    
    # Or use manual list for testing:
    # :20  21:40 41:60
    ARXIV_PAPERS = ARXIV_PAPERS[61:80]

    for paper_id in ARXIV_PAPERS:
        print(f"\n--- Starting Process for {paper_id} ---")
        
        # 1. Download
        local_pdf_path = download_arxiv_paper(paper_id)
        
        if local_pdf_path:
            # 2. Process using V4.6
            parser = QuantumPaperParser(local_pdf_path)
            results = parser.extract_figures_v4_6()
            parser.close()
            
            print(f"[Done] Extracted {len(results)} figures to '{parser.output_folder}'")
        else:
            print("[Skip] Could not process due to download failure.")