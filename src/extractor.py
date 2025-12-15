from ultralytics import YOLO
import cv2
import numpy as np
import pypdfium2 as pdfium
import fitz  # PyMuPDF
import os
from huggingface_hub import hf_hub_download
from src.pdf_processor import PDFProcessor

# Stop PyMuPDF from spamming console on corrupt PDFs
try: fitz.TOOLS.mupdf_display_errors(False)
except: pass

class FigureExtractor:
    def __init__(self):
        print("[Extractor] Initializing Hybrid YOLO + Spatial Matcher...")
        
        # --- YOUR ORIGINAL ROBUST DOWNLOAD LOGIC ---
        self.model_file = "yolov8m-doclaynet.pt"
        self.repo_id = "hantian/yolo-doclaynet"
        
        if not os.path.exists(self.model_file):
            print(f"[Extractor] Model not found. Downloading {self.model_file}...")
            try:
                hf_hub_download(repo_id=self.repo_id, filename=self.model_file, local_dir=".")
            except Exception as e:
                print(f"[Extractor] Download failed ({e}). Fallback to yolov8n.pt")
                self.model_file = "yolov8n.pt"

        self.model = YOLO(self.model_file)
        # DocLayNet labels usually include 'Picture', 'Figure', 'Diagram'
        # Adjust these based on what your specific model detects
        self.target_labels = ['Picture', 'Figure', 'Image', 'Diagram'] 

    def extract_figures(self, pdf_path, output_folder):
        """
        Extracts figures and matches them to captions spatially.
        1. Renders Page -> YOLO Detection (Visual Box)
        2. Scans Text -> Caption Detection (Text Box)
        3. Matches Visual Box to nearest Text Box BELOW it.
        """
        if not os.path.exists(output_folder): os.makedirs(output_folder)

        filename_base = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        
        # We need two handles: one for Rendering (pdfium is fast/safe), one for Text (fitz)
        pdf_render = None
        pdf_proc = None

        try:
            pdf_render = pdfium.PdfDocument(pdf_path)
            pdf_proc = PDFProcessor(pdf_path) # Uses our new class
            n_pages = len(pdf_render)
            
            for i in range(n_pages):
                try:
                    # A. RENDER PAGE FOR YOLO
                    img_np = None
                    try:
                        # Scale=3 (~200 DPI) for good detection
                        pil_image = pdf_render[i].render(scale=3).to_pil()
                        img_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    except:
                        # Fallback to Fitz render if pdfium fails
                        try:
                            pix = pdf_proc.doc[i].get_pixmap(matrix=fitz.Matrix(3, 3))
                            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                            if pix.n == 3: img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                            elif pix.n == 4: img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
                        except:
                            continue # Both renders failed

                    if img_np is None: continue
                    h_img, w_img, _ = img_np.shape

                    # B. GET CAPTIONS (PDF Coordinates)
                    # We get list of {number: 1, bbox: [x0,y0,x1,y1], text: "..."}
                    captions = pdf_proc.extract_captions_on_page(i)

                    # C. RUN YOLO
                    # conf=0.25 removes weak predictions
                    yolo_results = self.model(img_np, verbose=False, conf=0.25)

                    # Calculate scale factor (YOLO Pixel -> PDF Point)
                    # PyMuPDF default is 72 DPI. Our render scale=3 means 72*3 = 216 DPI.
                    # scale factor = 1/3 (approx, but calculating explicitly is safer)
                    pdf_w = pdf_proc.doc[i].rect.width
                    scale_x = pdf_w / w_img
                    scale_y = pdf_proc.doc[i].rect.height / h_img

                    # D. MATCH BOXES
                    for r in yolo_results:
                        for box in r.boxes.data.cpu().numpy():
                            x1, y1, x2, y2, conf, cls = box
                            label = self.model.names[int(cls)]
                            
                            if label not in self.target_labels: continue
                            
                            # Filter small garbage (<50px)
                            if (x2-x1) < 50 or (y2-y1) < 50: continue

                            # Convert YOLO box to PDF coordinates
                            pdf_box_y2 = y2 * scale_y
                            pdf_box_x_center = ((x1 + x2) / 2) * scale_x

                            # Find nearest caption BELOW this box
                            best_match = None
                            min_dist = float('inf')

                            for cap in captions:
                                cap_y0 = cap['bbox'].y0
                                cap_x_center = (cap['bbox'].x0 + cap['bbox'].x1) / 2
                                
                                # Vertical Distance: Caption Top - Image Bottom
                                dist_y = cap_y0 - pdf_box_y2
                                
                                # Horizontal Alignment check
                                dist_x = abs(cap_x_center - pdf_box_x_center)

                                # HEURISTIC:
                                # 1. Caption must be below image (dist_y > -20 allowance)
                                # 2. Caption shouldn't be too far (e.g. > 150 points away)
                                # 3. X-alignment matters (penalize if far apart)
                                if -20 < dist_y < 150: 
                                    # Weighted score: Vertical distance + (Horizontal distance * 2)
                                    score = dist_y + (dist_x * 2.0)
                                    if score < min_dist:
                                        min_dist = score
                                        best_match = cap

                            # ONLY SAVE IF WE FOUND A CAPTION MATCH
                            if best_match:
                                final_fig_num = best_match['number']
                                final_caption = best_match['text']
                                
                                # Crop and Save
                                x1, y1 = max(0, int(x1)), max(0, int(y1))
                                x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
                                crop = img_np[y1:y2, x1:x2]
                                
                                save_name = f"{filename_base}_p{i+1}_fig{final_fig_num}.png"
                                save_path = os.path.join(output_folder, save_name)
                                cv2.imwrite(save_path, crop)
                                
                                results.append({
                                    "image_path": save_path,
                                    "page": i + 1,
                                    "figure_number": final_fig_num,
                                    "caption": final_caption
                                })
                            else:
                                # Skip detected object because it has no "Fig X" label nearby.
                                # This filters out random formulas/decorations YOLO mistook for figures.
                                pass

                except Exception as e:
                    # print(f"Page {i} error: {e}") 
                    continue

        except Exception as e:
            print(f"[Extractor Error] {filename_base}: {e}")
        finally:
            if pdf_render: pdf_render.close()
            if pdf_proc: pdf_proc.close()

        return results