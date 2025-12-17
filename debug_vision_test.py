import os
import requests
import shutil
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
import config

# --- SETUP ---
# The papers you requested
TEST_PAPERS = [
    "2407.06687", # The one with mixed figures
    "2501.05616", # The simple one
    "2504.01914"  # The future/invalid one
]

# Temporary output for debug
DEBUG_IMG_DIR = "debug_images_temp"
if not os.path.exists(DEBUG_IMG_DIR):
    os.makedirs(DEBUG_IMG_DIR)

def debug_main():
    print(f"--- DEBUGGING VISION AGENT ---")
    print(f"--- Testing {len(TEST_PAPERS)} Papers ---")
    
    # Init modules
    extractor = FigureExtractor()
    vision = VisionAgent()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for paper_id in TEST_PAPERS:
        print(f"\n{'='*40}")
        print(f"PROCESSING PAPER: {paper_id}")
        print(f"{'='*40}")

        # 1. Download
        pdf_path = download_paper(paper_id, session=session)
        if not pdf_path:
            print(f"❌ Failed to download {paper_id}. Skipping.")
            continue

        # 2. Extract Figures
        # We temporarily change config output dir to keep debug clean
        print(f"   Extracting figures from {pdf_path}...")
        figures = extractor.extract_figures(pdf_path, DEBUG_IMG_DIR)
        
        if not figures:
            print("   ⚠️ No figures found.")
            continue

        print(f"   Found {len(figures)} candidates. Running Vision Analysis...")

        # 3. Test Vision Logic
        for i, fig in enumerate(figures):
            img_path = fig['image_path']
            fig_name = f"P{fig['page']}-Fig{fig['figure_number']}"
            
            if not os.path.exists(img_path): continue

            # RUN CLASSIFICATION
            # This now runs the 2-Stage "Poison Pill" check
            score = vision.get_classification_score(img_path, fig['caption'])
            
            # Pretty Print Result
            status_icon = "✅" if score > 0.5 else "❌"
            
            # Specific check to see if it was a mixed figure that got caught
            # We infer this if the score is very low but it was extracted
            
            print(f"   [{status_icon}] {fig_name}: Score {score:.4f}")
            
            # Clean up debug image immediately to save space
            try:
                os.remove(img_path)
            except: pass

    # Cleanup PDF
    print("\n--- Cleaning up PDFs ---")
    if os.path.exists(config.PDF_DIR):
        shutil.rmtree(config.PDF_DIR)
        os.makedirs(config.PDF_DIR)
    
    print("--- Debug Run Complete ---")

if __name__ == "__main__":
    debug_main()