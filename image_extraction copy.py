import fitz  # PyMuPDF
import os
import requests  # For downloading files
from typing import List, Dict
import re
# ==========================================
# 1. USER INPUT SECTION
# ==========================================
# Add your arXiv IDs here. You can add one or many.

def load_arxiv_papers(file_path):
    """
    Loads a list of arXiv paper IDs from a text file into a Python list.
    
    Args:
        file_path (str): The path to the text file (e.g., 'paper_list_63.txt').
        
    Returns:
        list: A clean list of strings, where each string is an arXiv ID.
    """
    paper_list = []
    
    try:
        with open(file_path, 'r') as file:
            for line in file:
                # .strip() removes the newline character (\n) and extra spaces
                clean_line = line.strip()
                
                # Check if the line is not empty to avoid blank entries
                if clean_line:
                    paper_list.append(clean_line)
                    
        return paper_list

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return []
    
ARXIV_PAPERS = [
    # "arXiv:2504.01914",
    "arXiv:2501.05616",
    "arXiv:2509.00912",
    "arXiv:2401.15614",
    "arXiv:2408.13387"
]

# ==========================================
# 2. DOWNLOADER LOGIC
# ==========================================
def download_arxiv_paper(arxiv_id: str, save_folder: str = "downloaded_pdfs") -> str:
    """
    Downloads a paper from arXiv given its ID.
    Returns the path to the downloaded PDF.
    """
    # Clean the ID (remove 'arXiv:' prefix and spaces)
    clean_id = arxiv_id.replace("arXiv:", "").strip()
    pdf_url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    
    # Ensure directory exists
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
        
    save_path = os.path.join(save_folder, f"{clean_id}.pdf")
    
    # Check if already downloaded to save bandwidth
    if os.path.exists(save_path):
        print(f"[Info] {clean_id} already exists. Skipping download.")
        return save_path

    print(f"[Download] Downloading {clean_id} from arXiv...")
    try:
        response = requests.get(pdf_url, stream=True)
        response.raise_for_status() # Raise error for bad status codes
        
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"[Download] Successfully saved to {save_path}")
        return save_path
    except Exception as e:
        print(f"[Error] Failed to download {clean_id}: {e}")
        return None

# ==========================================
# 3. PARSER CLASS (Updated)
# ==========================================
class QuantumPaperParser:
    def __init__(self, pdf_path: str, base_output_folder: str = "extracted_data"):
        self.pdf_path = pdf_path
        self.filename = os.path.basename(pdf_path).replace(".pdf", "")
        
        # Create a specific subfolder for this paper's images
        self.output_folder = os.path.join(base_output_folder, self.filename)
        
        try:
            self.doc = fitz.open(self.pdf_path)
        except Exception as e:
            raise ValueError(f"Could not open PDF {pdf_path}: {e}")

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def extract_circuits_visually(self):
        print(f"[Processing] Adaptive Layout extraction for {self.filename}...")
        extracted_data = []

        for page_index in range(len(self.doc)):
            page = self.doc.load_page(page_index)
            page_width = page.rect.width
            
            # 1. GET LAYOUT ELEMENTS
            text_blocks = page.get_text("blocks")
            drawings = page.get_drawings()
            images = page.get_images(full=True)

            # 2. IDENTIFY CAPTIONS (Line-by-Line to fix merging issues)
            captions = []
            for b in text_blocks:
                full_text = b[4]
                bbox = fitz.Rect(b[:4])
                
                lines = full_text.split('\n')
                for line in lines:
                    if re.match(r'^fig(?:ure)?\.?\s*\d+', line.strip(), re.IGNORECASE):
                        captions.append(bbox)
                        break 

            captions.sort(key=lambda x: x.y0)
            
            # Deduplicate
            print(f"  [Info] Found {len(captions)} caption candidates on page {page_index+1}.")
            unique_captions = []
            if captions:
                unique_captions.append(captions[0])
                for current in captions[1:]:
                    last = unique_captions[-1]
                    if abs(current.y0 - last.y0) < 20: continue
                    unique_captions.append(current)

            # 3. PREPARE GRAPHICS
            graphical_rects = [fitz.Rect(p["rect"]) for p in drawings]
            for img in images:
                xref = img[0]
                graphical_rects.extend(page.get_image_rects(xref))

            # 4. EXTRACT PER CAPTION
            for i, cap_rect in enumerate(unique_captions):
                
                # --- NEW LOGIC: DETECT FIGURE TYPE (Wide vs. Column) ---
                
                # Heuristic: If caption center is roughly in the middle of the page (within 10%)
                # OR if the caption width is > 60% of page width
                caption_center_x = (cap_rect.x0 + cap_rect.x1) / 2
                page_center_x = page_width / 2
                
                is_wide = False
                # Check 1: Is caption very wide?
                if (cap_rect.width > page_width * 0.6):
                    is_wide = True
                # Check 2: Is caption centered? (Common for wide figures)
                elif abs(caption_center_x - page_center_x) < (page_width * 0.15):
                    is_wide = True
                
                # SET BOUNDARIES
                if is_wide:
                    # Look at the WHOLE page width
                    x_min, x_max = 0, page_width
                    col_type = "Wide"
                else:
                    # It's a column figure. Which side?
                    if cap_rect.x0 < page_center_x:
                        # Left Column (add 50px buffer to the right to avoid cutting wires)
                        x_min, x_max = 0, page_center_x + 50
                        col_type = "Left"
                    else:
                        # Right Column (add 50px buffer to the left)
                        x_min, x_max = page_center_x - 50, page_width
                        col_type = "Right"

                # --- END NEW LOGIC ---

                # Find Ceiling (Text strictly above)
                ceiling_y = 0 
                for b in text_blocks:
                    b_rect = fitz.Rect(b[:4])
                    if b_rect == cap_rect: continue
                    
                    # Ignore Headers/Footers (Top 50px or Bottom 50px)
                    # This fixes the issue where "IEEE Trans..." header cuts off the figure
                    if b_rect.y0 < 50 or b_rect.y1 > page.rect.height - 50:
                        continue

                    # Check column overlap
                    if not (b_rect.x1 < x_min or b_rect.x0 > x_max):
                        if b_rect.y1 < cap_rect.y0:
                            if b_rect.y1 > ceiling_y:
                                ceiling_y = b_rect.y1

                # Filter Graphics
                relevant_rects = []
                for g_rect in graphical_rects:
                    # 1. Column Check
                    if g_rect.x1 < x_min or g_rect.x0 > x_max: continue 
                    
                    # 2. Vertical Check
                    # Allow graphics to go a bit higher than ceiling (buffer) in case of tight spacing
                    if g_rect.y1 <= cap_rect.y0 + 10 and g_rect.y0 >= ceiling_y - 5:
                        if g_rect.width > 5 and g_rect.height > 5:
                            relevant_rects.append(g_rect)

                # Crop & Save
                if relevant_rects:
                    union_rect = relevant_rects[0]
                    for r in relevant_rects[1:]: union_rect |= r
                    
                    # Safe Padding (Expand the box slightly)
                    clip_rect = fitz.Rect(
                        max(x_min, union_rect.x0 - 15),
                        max(ceiling_y, union_rect.y0 - 15),
                        min(x_max, union_rect.x1 + 15),
                        min(page.rect.height, cap_rect.y0)
                    )
                    
                    # Render
                    pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=clip_rect, alpha=False)
                    
                    if pix.width > 50 and pix.height > 50:
                        image_name = f"{self.filename}_p{page_index+1}_fig_{i}.png"
                        save_path = os.path.join(self.output_folder, image_name)
                        pix.save(save_path)
                        
                        extracted_data.append({
                            "image_filename": image_name,
                            "source_pdf": self.filename,
                            "page_number": page_index + 1,
                            "image_index_on_page": i,
                            "file_path": save_path,
                            "bbox": [clip_rect.x0, clip_rect.y0, clip_rect.x1, clip_rect.y1]
                        })
                        print(f"  [Saved] Fig {i} (p{page_index+1}): {col_type}")

        return extracted_data

    def extract_content(self) -> List[Dict]:
        """
        Extracts images, metadata, and bounding boxes.
        """
        extracted_data = []
        print(f"[Processing] Parsing {self.filename} ({len(self.doc)} pages)...")

        for page_index in range(len(self.doc)):
            page = self.doc.load_page(page_index)
            image_list = page.get_images(full=True)

            for img_index, img_info in enumerate(image_list):
                xref = img_info[0]
                
                # --- BOUNDING BOX LOGIC ---
                rects = page.get_image_rects(xref)
                if not rects:
                    print("[Warning] No bounding box found for image, skipping.")
                    continue
                bbox = rects[0] 
                # --------------------------

                # Extract binary data
                base_image = self.doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Filter small images (< 2KB)
                if len(image_bytes) < 50: 
                    continue

                # Save Image
                image_name = f"{self.filename}_p{page_index+1}_i{img_index}.png"
                save_path = os.path.join(self.output_folder, image_name)

                with open(save_path, "wb") as f:
                    f.write(image_bytes)

                # Store Metadata
                record = {
                    "image_filename": image_name,
                    "source_pdf": self.filename,
                    "page_number": page_index + 1, # Human readable
                    "bbox": [bbox.x0, bbox.y0, bbox.x1, bbox.y1],
                    "file_path": save_path
                }
                extracted_data.append(record)
        
        return extracted_data

    def close(self):
        self.doc.close()

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    ARXIV_PAPERS = load_arxiv_papers("paper_list_63.txt")
    ARXIV_PAPERS = ARXIV_PAPERS[6: 7] 
    for paper_id in ARXIV_PAPERS:
        print(f"\n--- Starting Process for {paper_id} ---")
        
        # 1. Download
        local_pdf_path = download_arxiv_paper(paper_id)
        
        if local_pdf_path:
            # 2. Process
            parser = QuantumPaperParser(local_pdf_path)
            results = parser.extract_circuits_visually()
            parser.close()
            
            print(f"[Done] Extracted {len(results)} images to '{parser.output_folder}'")
        else:
            print("[Skip] Could not process due to download failure.")