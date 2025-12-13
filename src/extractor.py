import layoutparser as lp
import cv2
import numpy as np
from pdf2image import convert_from_path
import os

class FigureExtractor:
    def __init__(self):
        print("[Extractor] Loading PubLayNet Model...")
        # Deep Learning model for Document Layout Analysis
        self.model = lp.Detectron2LayoutModel(
            config_path='lp://PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x/config',
            extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.65],
            label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}
        )

    def extract_figures(self, pdf_path, output_folder):
        filename = os.path.basename(pdf_path).replace(".pdf", "")
        results = []
        
        try:
            # 200 DPI is a good balance of speed vs quality for OCR/VLM
            images = convert_from_path(pdf_path, dpi=200) 
        except Exception as e:
            print(f"[Extract Error] {e}")
            return []

        for i, image in enumerate(images):
            image_np = np.array(image)
            
            # Detect Layout
            layout = self.model.detect(image_np)
            
            # Get only Figure blocks
            figure_blocks = lp.Layout([b for b in layout if b.type == 'Figure'])
            
            for j, block in enumerate(figure_blocks):
                # Crop
                segment = block.crop_image(image_np)
                
                save_name = f"{filename}_p{i+1}_fig{j+1}.png"
                save_path = os.path.join(output_folder, save_name)
                
                # Save as RGB
                cv2.imwrite(save_path, cv2.cvtColor(segment, cv2.COLOR_RGB2BGR))
                
                # Basic caption placeholder
                # (Real caption extraction usually requires OCR or mapping back to PDF text)
                results.append({
                    "image_path": save_path,
                    "page": i+1,
                    "figure_number": j+1,
                    "caption": f"Figure {j+1} from Page {i+1}" 
                })
                
        return results