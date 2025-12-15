import json
import os
import requests
from datetime import datetime
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor
# IMPORTING YOUR SEPARATE AGENT
from src.vision_agent import VisionAgent 

# --- CONFIGURATION ---
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")
DEBUG_LOG_PATH = f"debug_comparison_{TIMESTAMP}.json"

def save_debug(entry):
    if not os.path.exists(DEBUG_LOG_PATH):
        with open(DEBUG_LOG_PATH, 'w') as f: json.dump([entry], f, indent=4)
    else:
        try:
            with open(DEBUG_LOG_PATH, 'r') as f: data = json.load(f)
            data.append(entry)
            with open(DEBUG_LOG_PATH, 'w') as f: json.dump(data, f, indent=4)
        except: pass

def main():
    print(f"--- Starting DUAL PAPER Comparison ---")
    print(f"--- Log File: {DEBUG_LOG_PATH} ---")
    
    # *** HARDCODED LIST FOR COMPARISON ***
    # 1. Negative Control (Physics Plot Paper) -> Should be REJECTED / Low Score
    # 2. Positive Control (Circuit Paper) -> Should be ACCEPTED / High Score
    paper_list = ["arXiv:2504.01914", "arXiv:2501.05616"] 

    print(f"--- Processing: {paper_list} ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    try:
        for paper_id in tqdm(paper_list, desc="Comparing Papers"):
            
            print(f"\n\n=== PROCESSING {paper_id} ===")
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path: 
                print(f"Failed to download {paper_id}")
                continue

            pdf_processor = PDFProcessor(pdf_path) 
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if len(figures) > 0:
                    print(f"   [i] Found {len(figures)} figures. Analyzing...")

                processed_images = set()

                for fig in figures:
                    
                    if fig['image_path'] in processed_images:
                        continue
                    processed_images.add(fig['image_path'])

                    if not os.path.exists(fig['image_path']): continue

                    # 1. Vision Score
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    
                    # 2. Extract Details (FORCE RUN - ignoring threshold to see raw model thought)
                    descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                    details = vision.extract_details(
                        fig['image_path'], 
                        fig['caption'], 
                        " ".join(descriptions)
                    )

                    # 3. Determine Status based on your VisionAgent's internal logic
                    # (Recall: We added logic to set is_circuit=False if gates are empty)
                    is_circuit = details.get("is_circuit", False)
                    status = "ACCEPTED" if is_circuit else "REJECTED"
                    
                    # 4. Console Output for quick analysis
                    if status == "ACCEPTED":
                        # Green-ish output for success
                        print(f"   [+] {fig['figure_number']}: SCORE {real_score:.2f} | GATES: {details.get('gates')}")
                    else:
                        # Standard output for rejection
                        print(f"   [-] {fig['figure_number']}: SCORE {real_score:.2f} | REASON: {details.get('reasoning', 'No reasoning')}")

                    # 5. Save full log
                    debug_entry = {
                        "paper_id": paper_id,
                        "figure": fig['figure_number'],
                        "score": round(real_score, 4),
                        "status": status,
                        "gates": details.get("gates", []),
                        "reasoning": details.get("reasoning", ""),
                        "raw_output": details
                    }
                    save_debug(debug_entry)

            except Exception as e:
                print(f"Error processing {paper_id}: {e}")
            finally:
                pdf_processor.close()

    finally:
        session.close()
        print(f"\n--- COMPARISON DONE ---")
        print(f"Check {DEBUG_LOG_PATH} to set your final threshold.")

if __name__ == "__main__":
    main()