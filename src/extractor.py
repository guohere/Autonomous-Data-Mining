from ultralytics import YOLO
import cv2
import numpy as np
import pypdfium2 as pdfium
import os
from huggingface_hub import hf_hub_download

class FigureExtractor:
    def __init__(self):
        print("[Extractor] Initializing YOLOv8 (DocLayNet)...")
        
        # 1. Define Model Name and File
        self.model_file = "yolov8m-doclaynet.pt"
        self.repo_id = "hantian/yolo-doclaynet"
        
        # 2. Check or Download
        if not os.path.exists(self.model_file):
            print(f"[Extractor] Model not found locally. Downloading from HuggingFace...")
            try:
                hf_hub_download(
                    repo_id=self.repo_id,
                    filename=self.model_file,
                    local_dir="." # Save to current directory
                )
                print("[Extractor] Download complete.")
            except Exception as e:
                print(f"[Extractor] Download Failed: {e}")
                print("[Extractor] Falling back to standard YOLOv8n (Results may be poor).")
                self.model_file = "yolov8n.pt"

        # 3. Load Model
        try:
            self.model = YOLO(self.model_file)
        except Exception as e:
            print(f"[Extractor] Failed to load model: {e}")
            raise e

        # Classes we care about in DocLayNet
        self.target_labels = ['Picture', 'Figure', 'Image']

    def extract_figures(self, pdf_path, output_folder):
        """
        Extracts figures using YOLOv8 + PyPDFium2.
        Returns list of dicts with image paths and metadata.
        """
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        filename = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        pdf = None

        try:
            # Open PDF
            pdf = pdfium.PdfDocument(pdf_path)
            n_pages = len(pdf)
            
            # Process page by page
            for i in range(n_pages):
                page = pdf[i]
                # Scale 3 ~= 200 DPI
                pil_image = page.render(scale=3).to_pil()
                
                # Convert to CV2 (BGR)
                img_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                height, width, _ = img_np.shape

                # Run Inference
                yolo_results = self.model(img_np, verbose=False, conf=0.25)

                fig_count = 0
                for result in yolo_results:
                    boxes = result.boxes.data.cpu().numpy()
                    
                    for box in boxes:
                        x1, y1, x2, y2, conf, cls = box
                        label = self.model.names[int(cls)]
                        
                        if label in self.target_labels:
                            # --- FORMULA FILTER ---
                            box_w = x2 - x1
                            box_h = y2 - y1
                            aspect_ratio = box_w / box_h
                            
                            # Filter small noise or wide ribbons (formulas)
                            if box_w < 50 or box_h < 50 or aspect_ratio > 10:
                                continue
                            # ----------------------

                            fig_count += 1
                            
                            # Safe Crop
                            x1, y1 = max(0, int(x1)), max(0, int(y1))
                            x2, y2 = min(width, int(x2)), min(height, int(y2))
                            
                            crop = img_np[y1:y2, x1:x2]
                            
                            save_name = f"{filename}_p{i+1}_fig{fig_count}.png"
                            save_path = os.path.join(output_folder, save_name)
                            
                            cv2.imwrite(save_path, crop)
                            
                            results.append({
                                "image_path": save_path,
                                "page": i + 1,
                                "figure_number": fig_count,
                                "caption": f"Page {i+1} Figure {fig_count}" # Placeholder
                            })

        except Exception as e:
            print(f"[Extract Error] {filename}: {e}")
        
        finally:
            if pdf:
                pdf.close() # Prevent memory leaks
                
        return results