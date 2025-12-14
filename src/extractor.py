from ultralytics import YOLO
import cv2
import numpy as np
import pypdfium2 as pdfium
import fitz
import os
import re
from huggingface_hub import hf_hub_download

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
        self.target_labels = ['Picture', 'Figure', 'Image']

    def find_caption_and_number(self, fitz_page, bbox, img_height):
        pdf_w = fitz_page.rect.width
        pdf_h = fitz_page.rect.height
        scale_y = pdf_h / img_height
        y_bottom = bbox[3] * scale_y
        
        # Look 150 points down for caption
        search_rect = fitz.Rect(0, y_bottom, pdf_w, y_bottom + 150)
        text = fitz_page.get_text("text", clip=search_rect)
        
        for line in text.split('\n'):
            clean_line = line.strip()
            # Regex for "Fig. 1" or "Figure 1"
            match = re.search(r"^Fig(ure)?\.?\s?(\d+)", clean_line, re.IGNORECASE)
            if match:
                return int(match.group(2)), clean_line
        return None, "No caption found"

    def extract_figures(self, pdf_path, output_folder):
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        filename = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        
        # Track saved figures per page to handle duplicates
        # Format: {page_num: {fig_num: (area, filepath)}}
        saved_figures = {} 

        pdf_render = None
        pdf_text = None

        try:
            pdf_render = pdfium.PdfDocument(pdf_path)
            pdf_text = fitz.open(pdf_path)
            n_pages = len(pdf_render)
            
            for i in range(n_pages):
                page_idx = i + 1
                if page_idx not in saved_figures: saved_figures[page_idx] = {}

                # Render
                page_render = pdf_render[i]
                pil_image = page_render.render(scale=3).to_pil()
                img_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                h_img, w_img, _ = img_np.shape
                
                # YOLO
                yolo_results = self.model(img_np, verbose=False, conf=0.25)

                for result in yolo_results:
                    for box in result.boxes.data.cpu().numpy():
                        x1, y1, x2, y2, conf, cls = box
                        label = self.model.names[int(cls)]
                        
                        if label in self.target_labels:
                            box_w = x2 - x1
                            box_h = y2 - y1
                            area = box_w * box_h
                            
                            # Filter small garbage
                            if box_w < 50 or box_h < 50: continue

                            # Find Real Number
                            real_fig_num, real_caption = self.find_caption_and_number(
                                pdf_text[i], [x1, y1, x2, y2], h_img
                            )
                            
                            final_fig_num = real_fig_num if real_fig_num else 0
                            
                            # --- DUPLICATE HANDLING (No more _part2) ---
                            # If we already have this Figure # on this Page...
                            if final_fig_num in saved_figures[page_idx]:
                                prev_area, prev_path = saved_figures[page_idx][final_fig_num]
                                # If new box is smaller/same, skip it (it's likely noise)
                                if area <= prev_area:
                                    continue
                                else:
                                    # If new box is BIGGER, it's the real one. Delete the old small one.
                                    try: os.remove(prev_path)
                                    except: pass
                                    # Remove from results list
                                    results = [r for r in results if r['image_path'] != prev_path]

                            # Save New Image
                            x1, y1 = max(0, int(x1)), max(0, int(y1))
                            x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
                            crop = img_np[y1:y2, x1:x2]
                            
                            save_name = f"{filename}_p{page_idx}_fig{final_fig_num}.png"
                            save_path = os.path.join(output_folder, save_name)
                            
                            cv2.imwrite(save_path, crop)
                            
                            # Register this save
                            saved_figures[page_idx][final_fig_num] = (area, save_path)
                            
                            results.append({
                                "image_path": save_path,
                                "page": page_idx,
                                "figure_number": final_fig_num,
                                "caption": real_caption
                            })

        except Exception as e:
            print(f"[Extract Error] {filename}: {e}")
        finally:
            if pdf_render: pdf_render.close()
            if pdf_text: pdf_text.close()
                
        return results