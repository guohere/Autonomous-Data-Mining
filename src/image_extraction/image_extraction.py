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

    def extract_figures_and_captions(self):
        print(f"[Processing] Region-based extraction for {self.filename}...")
        extracted_data = []

        for page_index in range(len(self.doc)):
            page = self.doc.load_page(page_index)
            page_width = page.rect.width
            page_height = page.rect.height
            
            # 1. GET TEXT BLOCKS (to find captions and ceilings)
            # blocks format: (x0, y0, x1, y1, "text", block_no, block_type)
            blocks = page.get_text("blocks")
            
            # 2. IDENTIFY CAPTIONS
            captions = []
            for b in blocks:
                text = b[4].strip()
                # Regex to find "Fig. 1" or "Figure 1" at start of block
                if re.match(r'^Fig(?:ure)?\.?\s*\d+', text, re.IGNORECASE):
                    captions.append({
                        "rect": fitz.Rect(b[:4]),
                        "text": text,
                        "y0": b[1] # Use top y-coordinate for sorting
                    })

            # Sort top-to-bottom to handle flow correctly
            captions.sort(key=lambda x: x["y0"])

            # 3. PROCESS EACH CAPTION
            for i, cap in enumerate(captions):
                cap_rect = cap["rect"]
                
                # --- A. Determine Column (Left / Right / Wide) ---
                caption_center_x = (cap_rect.x0 + cap_rect.x1) / 2
                page_center_x = page_width / 2
                
                # Heuristics for "Wide" figures
                is_wide = (cap_rect.width > page_width * 0.6) or \
                        (abs(caption_center_x - page_center_x) < page_width * 0.1)
                
                if is_wide:
                    x_min, x_max = 0, page_width
                    col_type = "Wide"
                elif cap_rect.x0 < page_center_x:
                    x_min, x_max = 0, page_center_x + 20 # +20 buffer
                    col_type = "Left"
                else:
                    x_min, x_max = page_center_x - 20, page_width # -20 buffer
                    col_type = "Right"

                # --- B. Find Ceiling (The Text Above) ---
                # We look for the lowest text block that is STRICTLY ABOVE the caption
                # and inside our column.
                ceiling_y = 50 # Default to top margin (ignore headers < 50)
                
                for b in blocks:
                    b_rect = fitz.Rect(b[:4])
                    
                    # Skip the caption itself
                    if b_rect == cap_rect: continue
                    
                    # Check horizontal overlap with our column
                    # If block is completely outside our x-range, skip it
                    if b_rect.x1 < x_min or b_rect.x0 > x_max:
                        continue

                    # Check vertical position (must be above caption)
                    if b_rect.y1 < cap_rect.y0:
                        # Update ceiling if this block is lower than current ceiling
                        if b_rect.y1 > ceiling_y:
                            ceiling_y = b_rect.y1
                
                # Safety: If ceiling is somehow below caption (shouldn't happen), reset
                if ceiling_y >= cap_rect.y0:
                    ceiling_y = 50

                # --- C. Define the Crop Box ---
                # The figure is the space between Ceiling and Caption Top
                # We add small padding to x (to catch wide axis labels)
                crop_rect = fitz.Rect(x_min, ceiling_y, x_max, cap_rect.y0)
                
                # Validate: If the space is tiny (<20px), it's probably not a figure 
                # (e.g., caption split across columns). Skip.
                if crop_rect.height < 20:
                    print(f"  [Skipping] Fig {i} on p{page_index+1}: Height too small ({crop_rect.height:.1f}px)")
                    continue

                # --- D. Render and Save ---
                # zoom=3 for high quality classification
                pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=crop_rect)
                
                # Check if image is blank (white)
                # (Optional: specialized function to check pixel data, but size check is usually enough)
                if pix.width < 50 or pix.height < 50:
                    continue

                image_name = f"{self.filename}_p{page_index+1}_fig_{i}.png"
                save_path = os.path.join(self.output_folder, image_name)
                
                pix.save(save_path)
                
                extracted_data.append({
                    "image_filename": image_name,
                    "caption_text": cap["text"], # <--- Now you have the caption!
                    "page": page_index + 1,
                    "type": col_type,
                    "bbox": [crop_rect.x0, crop_rect.y0, crop_rect.x1, crop_rect.y1],
                    "file_path": save_path
                })
                print(f"  [Saved] Fig {i} (p{page_index+1}) [{col_type}]: H={crop_rect.height:.0f}px")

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
            results = parser.extract_figures_and_captions()
            parser.close()
            
            print(f"[Done] Extracted {len(results)} images to '{parser.output_folder}'")
        else:
            print("[Skip] Could not process due to download failure.")