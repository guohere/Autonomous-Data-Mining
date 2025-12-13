from ultralytics import YOLO
import cv2
import numpy as np
import pypdfium2 as pdfium
import fitz  # PyMuPDF (for text & coordinate mapping)
import os
import re
from huggingface_hub import hf_hub_download

class FigureExtractor:
    def __init__(self):
        print("[Extractor] Initializing Hybrid YOLO + Text Matcher...")
        
        # 1. Load Model
        self.model_file = "yolov8m-doclaynet.pt"
        self.repo_id = "hantian/yolo-doclaynet"
        
        if not os.path.exists(self.model_file):
            print(f"[Extractor] Downloading model...")
            try:
                hf_hub_download(repo_id=self.repo_id, filename=self.model_file, local_dir=".")
            except:
                self.model_file = "yolov8n.pt" # Fallback

        self.model = YOLO(self.model_file)
        self.target_labels = ['Picture', 'Figure', 'Image']

    def find_caption_and_number(self, fitz_page, bbox, img_height):
        """
        Searches for text starting with 'Fig' below the given bbox.
        bbox format: [x1, y1, x2, y2] (in pixels)
        """
        # Convert pixel coordinates (YOLO) to PDF point coordinates (Fitz)
        # We need the page scale factor. 
        # YOLO image was rendered at scale=3 (~200 DPI). 
        # PDF points are 72 DPI.
        # Factor is roughly 1/3, but safest to use dimensions.
        
        pdf_w = fitz_page.rect.width
        pdf_h = fitz_page.rect.height
        
        # Calculate scale based on the image height YOLO saw vs PDF height
        scale_y = pdf_h / img_height
        
        # Scaled Bbox (x1, y1, x2, y2)
        # Note: We relax x coords to look for captions that might be wider than the image
        y_bottom = bbox[3] * scale_y
        
        # Search area: From bottom of image to +150 pixels down
        search_rect = fitz.Rect(0, y_bottom, pdf_w, y_bottom + 100)
        
        # Extract text in that strip
        text = fitz_page.get_text("text", clip=search_rect)
        
        # Clean up lines
        lines = text.split('\n')
        for line in lines:
            clean_line = line.strip()
            # Regex to find "Fig 1" or "Figure 12"
            match = re.search(r"^Fig(ure)?\.?\s?(\d+)", clean_line, re.IGNORECASE)
            if match:
                real_number = int(match.group(2))
                return real_number, clean_line
        
        return None, "No caption found"

    def extract_figures(self, pdf_path, output_folder):
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        filename = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        
        pdf_render = None
        pdf_text = None

        try:
            # 1. Open for Rendering (Images)
            pdf_render = pdfium.PdfDocument(pdf_path)
            
            # 2. Open for Text (Captions)
            pdf_text = fitz.open(pdf_path)
            
            n_pages = len(pdf_render)
            
            for i in range(n_pages):
                # Render Image
                page_render = pdf_render[i]
                pil_image = page_render.render(scale=3).to_pil()
                img_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                h_img, w_img, _ = img_np.shape

                # Get Text Page
                page_text = pdf_text[i]

                # Run YOLO
                yolo_results = self.model(img_np, verbose=False, conf=0.25)

                for result in yolo_results:
                    boxes = result.boxes.data.cpu().numpy()
                    
                    for box in boxes:
                        x1, y1, x2, y2, conf, cls = box
                        label = self.model.names[int(cls)]
                        
                        if label in self.target_labels:
                            # --- Filter Logic ---
                            box_w = x2 - x1
                            box_h = y2 - y1
                            if box_w < 50 or box_h < 50: continue
                            if (box_w / box_h) > 10: continue
                            # --------------------

                            # --- NEW: FIND REAL FIGURE NUMBER ---
                            real_fig_num, real_caption = self.find_caption_and_number(
                                page_text, 
                                [x1, y1, x2, y2], 
                                h_img
                            )
                            
                            # Fallback if no caption found (use sequential counter logic if you want, 
                            # or just use 0 to indicate "Unknown")
                            final_fig_num = real_fig_num if real_fig_num else 0
                            
                            # Crop & Save
                            x1, y1 = max(0, int(x1)), max(0, int(y1))
                            x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
                            crop = img_np[y1:y2, x1:x2]
                            
                            # Rename file to match real figure number if possible
                            # e.g., 2401.01392_p3_fig4.png
                            save_name = f"{filename}_p{i+1}_fig{final_fig_num}.png"
                            
                            # Handle duplicates (e.g. if detection split one fig into two)
                            if os.path.exists(os.path.join(output_folder, save_name)):
                                save_name = f"{filename}_p{i+1}_fig{final_fig_num}_part2.png"

                            save_path = os.path.join(output_folder, save_name)
                            cv2.imwrite(save_path, crop)
                            
                            results.append({
                                "image_path": save_path,
                                "page": i + 1,
                                "figure_number": final_fig_num, # <--- REAL NUMBER NOW
                                "caption": real_caption # <--- REAL CAPTION NOW
                            })

        except Exception as e:
            print(f"[Extract Error] {filename}: {e}")
        
        finally:
            if pdf_render: pdf_render.close()
            if pdf_text: pdf_text.close()
                
        return results