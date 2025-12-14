from ultralytics import YOLO
import cv2
import numpy as np
import pypdfium2 as pdfium
import fitz  # PyMuPDF
import os
import re
from huggingface_hub import hf_hub_download

# --- FIX 1: SILENCE MUPDF ERRORS ---
# This stops the console spam from corrupt PDFs
try:
    fitz.TOOLS.mupdf_display_errors(False)
except:
    pass

class FigureExtractor:
    def __init__(self):
        print("[Extractor] Initializing Hybrid YOLO + Text Matcher...")
        self.model_file = "yolov8m-doclaynet.pt"
        self.repo_id = "hantian/yolo-doclaynet"
        
        if not os.path.exists(self.model_file):
            try:
                hf_hub_download(repo_id=self.repo_id, filename=self.model_file, local_dir=".")
            except:
                self.model_file = "yolov8n.pt"

        self.model = YOLO(self.model_file)
        self.target_labels = ['Picture', 'Figure', 'Image', 'Diagram'] # Added Diagram

    def find_caption_and_number(self, fitz_page, bbox, img_height):
        try:
            pdf_w = fitz_page.rect.width
            pdf_h = fitz_page.rect.height
            scale_y = pdf_h / img_height
            y_bottom = bbox[3] * scale_y
            
            # Look 200 points down (increased range)
            search_rect = fitz.Rect(0, y_bottom, pdf_w, y_bottom + 200)
            text = fitz_page.get_text("text", clip=search_rect)
            
            for line in text.split('\n'):
                clean_line = line.strip()
                # Regex for "Fig 1", "Fig. 1", "Figure 1", "FIGURE 1"
                match = re.search(r"^Fig(ure)?\.?\s?(\d+)", clean_line, re.IGNORECASE)
                if match:
                    return int(match.group(2)), clean_line
            return None, "No caption found"
        except Exception:
            return None, "Caption Error"

    def extract_figures(self, pdf_path, output_folder):
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        filename = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        saved_figures = {} 

        pdf_render = None
        pdf_text = None

        try:
            # 1. Open PDF Handlers
            pdf_render = pdfium.PdfDocument(pdf_path)
            pdf_text = fitz.open(pdf_path)
            n_pages = len(pdf_render)
            
            for i in range(n_pages):
                # --- FIX 2: PAGE-LEVEL SAFETY ---
                # If one page fails (syntax error), we just skip it and continue
                try:
                    page_idx = i + 1
                    if page_idx not in saved_figures: saved_figures[page_idx] = {}

                    # --- RENDER STRATEGY ---
                    # Try PDFium first (Fast & Robust)
                    img_np = None
                    try:
                        page_render = pdf_render[i]
                        # Scale=3 gives roughly 200-300 DPI
                        pil_image = page_render.render(scale=3).to_pil()
                        img_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    except Exception as e:
                        # Fallback to Fitz if PDFium fails
                        try:
                            pix = pdf_text[i].get_pixmap(matrix=fitz.Matrix(3, 3))
                            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                            if pix.n == 3: img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                            elif pix.n == 4: img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
                        except:
                            continue # Both failed, skip page

                    if img_np is None: continue
                    
                    h_img, w_img, _ = img_np.shape
                    
                    # YOLO Detection
                    # Conf 0.20 is safer for complex academic plots
                    yolo_results = self.model(img_np, verbose=False, conf=0.20)

                    for result in yolo_results:
                        for box in result.boxes.data.cpu().numpy():
                            x1, y1, x2, y2, conf, cls = box
                            label = self.model.names[int(cls)]
                            
                            if label in self.target_labels:
                                box_w = x2 - x1
                                box_h = y2 - y1
                                area = box_w * box_h
                                
                                # Filter small icons/garbage (<50px)
                                if box_w < 50 or box_h < 50: continue

                                # Get Caption from Text Layer
                                real_fig_num, real_caption = self.find_caption_and_number(
                                    pdf_text[i], [x1, y1, x2, y2], h_img
                                )
                                
                                final_fig_num = real_fig_num if real_fig_num else 0
                                
                                # --- DUPLICATE HANDLING ---
                                if final_fig_num in saved_figures[page_idx]:
                                    prev_area, prev_path = saved_figures[page_idx][final_fig_num]
                                    if area <= prev_area:
                                        continue
                                    else:
                                        try: os.remove(prev_path)
                                        except: pass
                                        results = [r for r in results if r['image_path'] != prev_path]

                                # Save Image
                                x1, y1 = max(0, int(x1)), max(0, int(y1))
                                x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
                                crop = img_np[y1:y2, x1:x2]
                                
                                save_name = f"{filename}_p{page_idx}_fig{final_fig_num}.png"
                                save_path = os.path.join(output_folder, save_name)
                                
                                cv2.imwrite(save_path, crop)
                                
                                saved_figures[page_idx][final_fig_num] = (area, save_path)
                                
                                results.append({
                                    "image_path": save_path,
                                    "page": page_idx,
                                    "figure_number": final_fig_num,
                                    "caption": real_caption
                                })

                except Exception as e:
                    # Log error but DON'T CRASH
                    # print(f"  [Warn] Page {i+1} failed: {e}") 
                    continue

        except Exception as e:
            print(f"[Extract Error] {filename}: {e}")
        finally:
            if pdf_render: pdf_render.close()
            if pdf_text: pdf_text.close()
                
        return results