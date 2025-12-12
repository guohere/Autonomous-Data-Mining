# paper_utils.py
import fitz  # PyMuPDF
import os
import re
import requests
import time
import io
from typing import List, Dict, Tuple
from PIL import Image, ImageChops
from quantum_analysis import QuantumKnowledgeBase
# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
QUANTUM_ALGORITHMS = {
    "shor": "Shor's Algorithm (Factorization)",
    "grover": "Grover's Algorithm (Search)",
    "vqe": "Variational Quantum Eigensolver (VQE)",
    "qaoa": "QAOA (Optimization)",
    "deutsch": "Deutsch-Jozsa Algorithm",
    "bernstein": "Bernstein-Vazirani Algorithm",
    "qft": "Quantum Fourier Transform",
    "qpe": "Quantum Phase Estimation",
    "teleportation": "Quantum Teleportation",
    "simon": "Simon's Algorithm",
    "swap test": "Swap Test",
    "adder": "Quantum Adder"
}

QUANTUM_GATES = [
    "Hadamard", "CNOT", "CX", "Toffoli", "CCX", "Pauli-X", "Pauli-Y", "Pauli-Z", 
    "Phase", "S gate", "T gate", "CZ", "SWAP", "Fredkin", "CSWAP", 
    "Rotation", "RX", "RY", "RZ", "Measurement", "Measure"
]

def trim_whitespace(pil_image, padding=10):
    """Removes empty white borders from the image."""
    bg = Image.new(pil_image.mode, pil_image.size, (255, 255, 255))
    diff = ImageChops.difference(pil_image, bg)
    diff = ImageChops.add(diff, diff, 2.0, -100)
    bbox = diff.getbbox()
    
    if bbox:
        left, upper, right, lower = bbox
        width, height = pil_image.size
        new_left = max(0, left - padding)
        new_upper = max(0, upper - padding)
        new_right = min(width, right + padding)
        new_lower = min(height, lower + padding)
        return pil_image.crop((new_left, new_upper, new_right, new_lower))
    return pil_image 

def is_caption(text):
    """
    Check if text looks like a Figure caption (Strictly NO Tables).
    Matches: "Fig 1", "Figure 2", "Fig. 3"
    """
    pattern = r"^\s*(fig|figure|fig\.)\s*(\d+|[IVX]+)"
    return bool(re.match(pattern, text, re.IGNORECASE))

def extract_fig_number(text):
    """Extracts the integer number from a caption string."""
    # This was missing in your code!
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else 0

def is_significant_text(block):
    text = block[4].strip()
    if is_caption(text): return True
    if len(text) < 35: return False 
    return True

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
    
def download_arxiv_paper(paper_id: str, save_folder: str = "downloaded_pdfs") -> str:
    # 1. Clean the ID
    clean_id = paper_id.replace("arXiv:", "").replace("arxiv:", "").strip()
    
    # 2. Setup paths
    pdf_url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    if not os.path.exists(save_folder): 
        os.makedirs(save_folder)
    
    save_path = os.path.join(save_folder, f"{clean_id}.pdf")
    
    # 3. Check Cache (Must be > 10KB to be a valid paper)
    if os.path.exists(save_path) and os.path.getsize(save_path) > 20000:
        print(f"[Cache] Found local file for {clean_id}. Skipping download.")
        return save_path

    # 4. Headers to avoid 403
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
    }

    try:
        time.sleep(3)

        response = requests.get(pdf_url, headers=headers, timeout=30)
        
        if response.status_code == 403:
            print(f"[BLOCKED] ArXiv refused connection for {clean_id}.")
            return None
            
        if response.status_code == 200:
            # --- THE ULTIMATE CHECK ---
            # Real PDFs always start with %PDF. HTML starts with <html or <!DOCTYPE
            if not response.content.startswith(b"%PDF"):
                print(f"[Error] {clean_id}: Content is NOT a PDF (likely HTML). Skipping.")
                return None
            # --------------------------

            with open(save_path, "wb") as f:
                f.write(response.content)
            
            print(f"[Download] Success: {clean_id}")
            time.sleep(3) 
            return save_path
            
    except Exception as e:
        print(f"[Error] Download failed: {e}")
        return None

# ==========================================
# 2. PARSER CLASS
# ==========================================

class QuantumPaperParser:
    # UPDATED: Added paper_id here so we can save it later
    def __init__(self, pdf_path: str, paper_id, kb_engine, base_output_folder: str = "extracted_data"):
        self.pdf_path = pdf_path
        self.paper_id = paper_id  # Store the ID
        self.kb = kb_engine
        self.filename = os.path.basename(pdf_path).replace(".pdf", "")
        self.output_folder = os.path.join(base_output_folder, self.filename)
        
        try:
            self.doc = fitz.open(self.pdf_path)
        except Exception as e:
            raise ValueError(f"Could not open PDF {pdf_path}: {e}")

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
    
    def extract_quantum_info(self, caption_text: str, description_list: List[str]) -> Dict:
        """
        Attempts to identify the algorithm and gates using simple keyword matching
        against the caption and the referenced paragraph.
        """
        
        # 1. Prepare the context (Caption is most important)
        # We join descriptions, but limit length to avoid confusing the model with too much noise
        context_text = caption_text + " " + " ".join(description_list)[:2000]
        
        # 2. Extract Gates (Regex based - Safe)
        gates = self.kb.extract_gates(context_text)
        
        # 3. Predict Algorithm (Hybrid: Keyword + Semantic)
        # We use the same context text to find the "Problem"
        algo = self.kb.predict_algorithm(context_text)
        
        return {
            "quantum_problem": algo,
            "quantum_gates": gates
        }
    
    def extract_captions_list(self) -> List[Dict]:
        """Scans the document for captions and returns them as a list."""
        print(f"[Processing] Extracting Caption List for {self.filename}...")
        captions_list = []
        for page_num, page in enumerate(self.doc):
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: b[1]) # Sort vertically
            for block in blocks:
                text = block[4].strip()
                if is_caption(text):
                    captions_list.append({
                        "page": page_num + 1,
                        "text": text
                    })
        return captions_list

    def extract_clean_text(self) -> str:
        """Extracts text but removes captions."""
        print(f"[Processing] Extracting Clean Text for {self.filename}...")
        full_text = []
        for page in self.doc:
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: b[1])
            for block in blocks:
                text = block[4].strip()
                if is_caption(text) or text.isdigit(): continue
                full_text.append(text)
        return "\n\n".join(full_text)
    
    def find_text_references(self, full_text: str, fig_num: int) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Searches the main text for mentions of "Fig X" or "Figure X".
        Returns:
            1. List of descriptive snippets (context windows).
            2. List of (start, end) tuples for those snippets.
        """
        descriptions = []
        positions = []
        
        # Regex to find references in body text
        pattern_str = rf"\b(?:fig\.?|figure)s?\s*{fig_num}(?!\d)"
        search_pattern = re.compile(pattern_str, re.IGNORECASE)
        
        for match in search_pattern.finditer(full_text):
            # Define Context Window (300 chars before and after)
            start_idx = max(0, match.start() - 300)
            end_idx = min(len(full_text), match.end() + 300)
            
            # Extract the text
            snippet = full_text[start_idx:end_idx].replace("\n", " ")
            descriptions.append(f"...{snippet}...")
            positions.append((start_idx, end_idx))
            
        return descriptions, positions

    def extract_metadata(self) -> Tuple[List[Dict], str]:
        """
        Main function to generate the final JSON-like structure.
        Returns: (metadata_list, clean_full_text)
        """
        print(f"[Processing] Metadata Extraction for {self.filename}...")
        
        # 1. Get the Clean Text first (to search in)
        full_clean_text = self.extract_clean_text()
        
        metadata_list = []

        for page_num, page in enumerate(self.doc):
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: b[1])

            for block in blocks:
                text = block[4].strip()
                
                if is_caption(text):
                    # --- CORE METADATA ---
                    fig_number = extract_fig_number(text)
                    
                    # --- CONTEXT EXTRACTION ---
                    # Search the main body text for references to this specific figure
                    descs, positions = self.find_text_references(full_clean_text, fig_number)

                    quantum_info = self.extract_quantum_info(text, descs)

                    # --- BUILD DICTIONARY ---
                    meta = {
                        "arxiv_number": self.paper_id,
                        "page_number": page_num + 1,
                        "figure_number": fig_number,
                        "caption_text": text,
                        
                        # The "Hard" parts (Placeholders for future AI step)
                        "quantum_gates": quantum_info["quantum_gates"], 
                        "quantum_problem": quantum_info["quantum_problem"],
                        
                        # The Text Analysis parts
                        "descriptions": descs,
                        "text_positions": positions
                    }
                    metadata_list.append(meta)
        
        return metadata_list, full_clean_text
    
    def get_column_bounds(self, page, cap_rect):
        page_w = page.rect.width
        cap_center = (cap_rect.x0 + cap_rect.x1) / 2
        if cap_rect.width > 0.6 * page_w: return 0, page_w 
        if cap_center < page_w * 0.45: return 0, (page_w * 0.5) - 15
        elif cap_center > page_w * 0.55: return (page_w * 0.5) + 15, page_w
        return 0, page_w

    def get_content_bbox(self, page, y_min, y_max, scan_x0, scan_x1):
        x0, y0, x1, y1 = scan_x1, y_max, scan_x0, y_min
        found = False
        for item in page.get_drawings() + page.get_images(full=True):
            rects = page.get_image_rects(item[0]) if isinstance(item, tuple) else [item["rect"]]
            for r in rects:
                if y_min < r.y1 and r.y0 < y_max and r.x1 > scan_x0 and r.x0 < scan_x1:
                    x0 = min(x0, r.x0); y0 = min(y0, r.y0); x1 = max(x1, r.x1); y1 = max(y1, r.y1)
                    found = True
        return fitz.Rect(max(scan_x0, x0), y0, min(scan_x1, x1), y1) if found else None

    def extract_figures(self):
        """Extracts, crops, and saves images based on captions (Preserving User Logic)."""
        print(f"[Processing] Extracting Images for {self.filename}...") # Changed filename to paper_id if needed
        
        # ### NEW: Change list to dictionary
        figure_map = {} 
        
        if not self.doc:
            return figure_map
        
        # Ensure output directory exists
        output_dir = os.path.join(self.output_folder, "figures")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Iterate pages
        for page_index, page in enumerate(self.doc):
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: b[1])
            
            # Helper function (assuming these exist in your class or utils)
            # is_caption, get_column_bounds, etc.
            captions = [b for b in blocks if is_caption(b[4])] # Added self. if method is in class
            
            for i, cap_block in enumerate(captions):
                cap_rect = fitz.Rect(cap_block[:4])
                
                # --- YOUR CROPPING LOGIC (KEPT EXACTLY AS IS) ---
                scan_x0, scan_x1 = self.get_column_bounds(page, cap_rect)
                ceiling_y = 50
                for b in blocks:
                    b_rect = fitz.Rect(b[:4])
                    if b_rect.y1 < cap_rect.y0 and max(0, min(b_rect.x1, scan_x1) - max(b_rect.x0, scan_x0)) > 20:
                        if is_significant_text(b) and b_rect.y1 > ceiling_y: 
                            ceiling_y = b_rect.y1
                
                content_box = self.get_content_bbox(page, ceiling_y, cap_rect.y0, scan_x0, scan_x1)
                
                # Define crop area
                if content_box:
                    final_crop = fitz.Rect(content_box.x0 - 30, max(ceiling_y, content_box.y0 - 30), content_box.x1 + 30, min(cap_rect.y0, content_box.y1 + 30))
                else:
                    final_crop = fitz.Rect(scan_x0, ceiling_y, scan_x1, cap_rect.y0)
                
                # --- SAVING & MAPPING LOGIC ---
                if final_crop.height > 10:
                    try:
                        pix = page.get_pixmap(clip=final_crop, dpi=300)
                        # Ensure you import io and trim_whitespace
                        img = trim_whitespace(Image.open(io.BytesIO(pix.tobytes("png"))))
                        
                        # Extract Label
                        match = re.match(r"(?i)^\s*(fig|figure|fig\.|table)\s*(\d+)", cap_block[4].strip())
                        
                        if match:
                            # ### NEW: Extract the actual number "1" to use as Key
                            fig_type = match.group(1) # e.g. "Figure"
                            fig_number = match.group(2) # e.g. "1"
                            
                            label = f"{fig_type}_{fig_number}" # e.g. "Figure_1"
                            fname = f"{self.filename}_p{page_index+1}_{label}.png"
                            save_path = os.path.join(output_dir, fname)
                            
                            img.save(save_path)
                            
                            # ### NEW: Map "1" -> "/full/path/to/image.png"
                            figure_map[fig_number] = save_path
                            
                        else:
                            # Fallback for unnumbered figures
                            fname = f"{self.filename}_p{page_index+1}_fig_{i}.png"
                            save_path = os.path.join(output_dir, fname)
                            img.save(save_path)
                            
                    except Exception as e:
                        print(f"[Warning] Failed to crop figure: {e}")
                        pass
                        
        # ### NEW: Return the map instead of list
        return figure_map

    def close(self):
        self.doc.close()