import fitz  # PyMuPDF
import cv2
import numpy as np
import pypdfium2 as pdfium
import os
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from src.pdf_processor import PDFProcessor

# Stop PyMuPDF from spamming console on corrupt PDFs
try: fitz.TOOLS.mupdf_display_errors(False)
except: pass

class FigureExtractor:
    def __init__(self):
        """
        Initialize the Extractor by downloading and loading the YOLOv8-DocLayNet model.
        
        Raises
        ------
        Exception
            If the model cannot be downloaded or loaded.
        """

        print("[Extractor] Initializing Hybrid YOLO + Spatial Matcher...")
        
        # --- STRICT MODEL SELECTION ---
        self.model_file = "yolov8m-doclaynet.pt"
        self.repo_id = "hantian/yolo-doclaynet"
        
        if not os.path.exists(self.model_file):
            print(f"[Extractor] {self.model_file} not found. Downloading from Hugging Face...")
            try:
                hf_hub_download(repo_id=self.repo_id, filename=self.model_file, local_dir=".")
                print(f"[Extractor] Download complete: {self.model_file}")
            except Exception as e:
                print(f"[Extractor CRITICAL] Failed to download {self.model_file}: {e}")
                # We raise the error to stop execution because we do NOT want the fallback model.
                raise e

        # Load the strict model
        self.model = YOLO(self.model_file)
        
        # Standard DocLayNet labels
        # Note: Depending on the specific version of the model, labels might vary slightly.
        # usually: 0: Caption, 1: Footnote, 2: Formula, 3: List-item, 4: Page-footer, 
        # 5: Page-header, 6: Picture, 7: Section-header, 8: Table, 9: Text, 10: Title
        # We target 'Picture' (or 'Figure' / 'Image' if names differ)
        self.target_labels = ['Picture', 'Figure', 'Image', 'Diagram'] 

    def extract_figures(self, pdf_path, output_folder):
        """
        Orchestrates the extraction of figures from a PDF file.

        This method implements a complex pipeline:
        1. **Rendering**: Renders PDF pages to high-resolution images using `pdfium`.
        2. **Detection**: Runs YOLOv8 object detection to find all visual elements (figures).
        3. **Text Mining**: Uses `PDFProcessor` to locate "Fig. X" captions on the page.
        4. **Spatial Matching**: Algorithms correlate visual bounding boxes with caption 
           bounding boxes based on vertical proximity and horizontal alignment.
        5. **Cropping**: Extracts the matched visual region and saves it as a PNG.

        Parameters
        ----------
        pdf_path : str
            The absolute path to the source PDF file.
        output_folder : str
            The directory where extracted images will be saved.

        Returns
        -------
        List[Dict[str, Any]]
            A list of dictionaries representing successfully extracted figures.
            Each dictionary contains:
            - "image_path": str (Path to the saved PNG)
            - "page": int (Page number, 1-based)
            - "figure_number": int (The extracted figure number)
            - "caption": str (The full text of the matched caption)

        Notes
        -----
        The matching heuristic uses a scoring system:
        `Score = Vertical_Gap + (Horizontal_Misalignment * 0.5)`
        
        Lower scores are better. The algorithm prioritizes captions that are directly
        below an image (small vertical gap) and center-aligned.
        """
        if not os.path.exists(output_folder): os.makedirs(output_folder)

        filename_base = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        
        # We need two handles: 
        # 1. pdfium for high-quality image rendering
        # 2. PDFProcessor (fitz) for text extraction
        pdf_render = None
        pdf_proc = None

        try:
            pdf_render = pdfium.PdfDocument(pdf_path)
            pdf_proc = PDFProcessor(pdf_path)
            n_pages = len(pdf_render)
            
            for i in range(n_pages):
                try:
                    # --- A. SETUP COORDINATES ---
                    # Get page dimensions from fitz to normalize coordinates (0.0 to 1.0)
                    page_obj = pdf_proc.doc[i]
                    page_w = page_obj.rect.width
                    page_h = page_obj.rect.height
                    
                    # --- B. RENDER PAGE FOR YOLO ---
                    try:
                        pil_image = pdf_render[i].render(scale=3).to_pil()
                        img_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    except:
                        continue 

                    if img_np is None: continue
                    img_h, img_w, _ = img_np.shape

                    # --- C. GET CAPTIONS (Text Stream) ---
                    # Returns list of {number: 1, bbox: fitz.Rect, text: "..."}
                    captions = pdf_proc.extract_captions_on_page(i)
                    if not captions: continue # No captions = no figures to extract

                    # --- D. RUN YOLO ---
                    yolo_results = self.model(img_np, verbose=False, conf=0.25)

                    detected_boxes = []
                    for r in yolo_results:
                        for box in r.boxes.data.cpu().numpy():
                            x1, y1, x2, y2, conf, cls = box
                            label = self.model.names[int(cls)]
                            
                            if label not in self.target_labels: continue
                            
                            # Filter small garbage (<50px)
                            if (x2-x1) < 50 or (y2-y1) < 50: continue

                            # Normalize YOLO Box to 0.0-1.0 relative to IMAGE size
                            norm_box = {
                                "x0": x1 / img_w,
                                "y0": y1 / img_h,
                                "x1": x2 / img_w,
                                "y1": y2 / img_h,
                                "center_x": ((x1 + x2) / 2) / img_w,
                                "bottom_y": y2 / img_h,
                                "raw_crop": (int(x1), int(y1), int(x2), int(y2))
                            }
                            detected_boxes.append(norm_box)

                    # --- E. SPATIAL MATCHING ---
                    # Match every Caption to the nearest Image Box
                    used_boxes = set()
                    
                    for cap in captions:
                        # Normalize Caption BBox (PDF Coordinates)
                        c_bbox = cap['bbox']
                        c_center_x = ((c_bbox.x0 + c_bbox.x1) / 2) / page_w
                        c_top_y = c_bbox.y0 / page_h

                        best_box_idx = -1
                        min_dist = float('inf')

                        for idx, box in enumerate(detected_boxes):
                            if idx in used_boxes: continue
                            
                            # 1. Horizontal Alignment (Column Check)
                            # Centers must be aligned. Threshold 0.2 means they must be 
                            # within 20% of page width of each other.
                            x_dist = abs(box['center_x'] - c_center_x)
                            if x_dist > 0.20: continue 

                            # 2. Vertical Position
                            # Caption (c_top_y) should be BELOW Image Bottom (box['bottom_y'])
                            # Calculate gap: positive means caption is below image
                            gap = c_top_y - box['bottom_y']
                            
                            # Rules:
                            # - Allow small overlap (-0.05) because YOLO boxes can be loose
                            # - Max gap 0.15 (caption must be somewhat close)
                            if -0.05 < gap < 0.15:
                                # Score = Gap + Penalty for X-misalignment
                                score = gap + (x_dist * 0.5)
                                if score < min_dist:
                                    min_dist = score
                                    best_box_idx = idx

                        # IF MATCH FOUND
                        if best_box_idx != -1:
                            box = detected_boxes[best_box_idx]
                            used_boxes.add(best_box_idx)
                            
                            # Crop and Save
                            x1, y1, x2, y2 = box['raw_crop']
                            # Add slight padding (10px) to crop
                            x1, y1 = max(0, x1-10), max(0, y1-10)
                            x2, y2 = min(img_w, x2+10), min(img_h, y2+10)
                            
                            crop = img_np[y1:y2, x1:x2]
                            
                            save_name = f"{filename_base}_p{i+1}_fig{cap['number']}.png"
                            save_path = os.path.join(output_folder, save_name)
                            cv2.imwrite(save_path, crop)
                            
                            results.append({
                                "image_path": save_path,
                                "page": i + 1,
                                "figure_number": cap['number'],
                                "caption": cap['text']
                            })

                except Exception as e:
                    # print(f"Page {i} error: {e}") 
                    continue

        except Exception as e:
            print(f"[Extractor Error] {filename_base}: {e}")
        finally:
            if pdf_render: pdf_render.close()
            if pdf_proc: pdf_proc.close()

        return results