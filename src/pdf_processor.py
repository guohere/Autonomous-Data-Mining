import fitz  # PyMuPDF
import os
import re
from PIL import Image
import io
import config

def is_caption(text):
    return bool(re.match(r"^\s*(fig|figure|fig\.)\s*(\d+)", text, re.IGNORECASE))

def get_fig_number(text):
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else 0

class PDFProcessor:
    def __init__(self, pdf_path):
        self.doc = fitz.open(pdf_path)
        self.filename = os.path.basename(pdf_path).replace(".pdf", "")

    def get_full_text(self):
        """Returns clean text without captions."""
        full_text = []
        for page in self.doc:
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: b[1])
            for b in blocks:
                if not is_caption(b[4]):
                    full_text.append(b[4])
        return "\n".join(full_text)

    def extract_figures(self):
        """Returns list of dicts with cropped image paths and metadata."""
        figures = []
        
        for i, page in enumerate(self.doc):
            blocks = page.get_text("blocks")
            captions = [b for b in blocks if is_caption(b[4])]
            
            for cap in captions:
                # [Simplified Logic] Crop area above caption
                r = fitz.Rect(cap[:4])
                # Heuristic: Take the full width of column above caption
                clip_rect = fitz.Rect(max(0, r.x0 - 250), max(0, r.y0 - 300), min(page.rect.width, r.x1 + 250), r.y0)
                
                try:
                    pix = page.get_pixmap(clip=clip_rect, dpi=200)
                    if pix.height < 50 or pix.width < 50: continue
                    
                    fig_num = get_fig_number(cap[4])
                    img_filename = f"{self.filename}_Fig{fig_num}.png"
                    save_path = os.path.join(config.FINAL_IMAGE_DIR, img_filename)
                    
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    img.save(save_path)

                    
                    
                    figures.append({
                        "image_path": save_path,
                        "caption": cap[4].strip(),
                        "page": i + 1,
                        "number": fig_num
                    })
                except Exception as e:
                    continue
        return figures

    def close(self):
        self.doc.close()