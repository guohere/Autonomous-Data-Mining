import csv
import json
import os
import requests
import shutil
from datetime import datetime
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor
from src.ocr_agent import OCRAgent

# --- CONFIGURATION ---
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"

# Set to True to re-scan everything. False to resume.
RERUN_MODE = True 

NEGATIVE_KEYWORDS = [
    "plot", "graph", "performance", "error rate", 
    "fidelity", "learning curve", "confusion matrix",
    "architecture overview", "neural network"
]

def save_debug(entry):
    if not os.path.exists(DEBUG_LOG_PATH):
        with open(DEBUG_LOG_PATH, 'w') as f:
            json.dump([entry], f, indent=4)
    else:
        try:
            with open(DEBUG_LOG_PATH, 'r') as f:
                data = json.load(f)
            data.append(entry)
            with open(DEBUG_LOG_PATH, 'w') as f:
                json.dump(data, f, indent=4)
        except: pass

def main():
    print(f"--- Starting Project Exam {config.EXAM_ID} (Probabilistic Mode) ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # Resume/Restart Logic
    dataset = {}
    already_mined_ids = set()

    if RERUN_MODE:
        if os.path.exists(config.FINAL_JSON_PATH):
            shutil.copy(config.FINAL_JSON_PATH, config.FINAL_JSON_PATH + ".bak")
            dataset = {}
    else:
        if os.path.exists(config.FINAL_JSON_PATH):
            with open(config.FINAL_JSON_PATH, 'r') as f:
                dataset = json.load(f)
            for item in dataset.values():
                pid = item.get('arxiv_id')
                if pid: already_mined_ids.add(pid)
            print(f"[Resume] Loaded {len(dataset)} items.")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    ocr = OCRAgent()           
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    paper_counts = {} 
    paper_details = {}
    total_extracted = len(dataset)
    
    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            
            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[Goal Reached] Collected {total_extracted} images.")
                break

            if not RERUN_MODE and paper_id in already_mined_ids:
                continue 
            
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                paper_counts[paper_id] = 0
                paper_details[paper_id] = "Download Failed"
                continue

            valid_count = 0
            current_paper_figs = []
            
            # Init Text Processor (for mining descriptions later)
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                for fig in figures:
                    debug_entry = {
                        "paper_id": paper_id,
                        "page":f"P {fig['page']}",
                        "figure": f"Fig {fig['figure_number']}",
                        "status": "PENDING",
                        "confidence": 0.0,
                        "model_output": ""
                    }

                    # 1. Fast Keyword Filter
                    caption_lower = fig['caption'].lower()
                    if any(k in caption_lower for k in NEGATIVE_KEYWORDS):
                        debug_entry['status'] = "REJECTED_KEYWORD"
                        save_debug(debug_entry)
                        try: os.remove(fig['image_path'])
                        except: pass
                        continue

                    # 2. Vision Analysis (Now returns Real Confidence)
                    # The "threshold" logic is inside vision_agent.py (default < 0.5)
                    
                    # LOGGING THE SCORE
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > 0.75:
                        debug_entry['status'] = "ACCEPTED"
                        
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)
                        ocr_text = ocr.extract_text(fig['image_path'])

                        details = vision.extract_details(
                        fig['image_path'], 
                        fig['caption'], 
                        ocr_text, 
                        paper_context_str
                        )
                        
                        dataset[entry_key] = {
                            "arxiv_id": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "caption": fig['caption'],
                            "analysis": details, # Now contains smarter "algorithm" and "gates"
                            "ocr_text": ocr_text,       # Contains 'gates', 'algorithm'
                            "descriptions": descriptions, 
                            "text_position": positions,  
                            "hybrid_score": real_score   # Save the probability!
                        }
                        
                        valid_count += 1
                        total_extracted += 1
                        current_paper_figs.append(f"P{fig['page']}-Fig{fig['figure_number']}({real_score:.2f})")
                        with open(config.FINAL_JSON_PATH, 'w') as f:
                            json.dump(dataset, f, indent=4)
                    else:
                        # -----------------------------------------------------
                        # REJECTED (Low Score)
                        # -----------------------------------------------------
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        debug_entry['model_output'] = "Skipped Detail Extraction"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)

            except Exception as e:
                print(f"[Error] {paper_id}: {e}")
                paper_counts[paper_id] = 0
            finally:
                pdf_processor.close() 

            paper_counts[paper_id] = valid_count
            paper_details[paper_id] = "; ".join(current_paper_figs) if current_paper_figs else "None"
            
            if valid_count > 0:
                tqdm.write(f"[Status] {paper_id}: +{valid_count} circuits.")

    finally:
        session.close()

    # Final CSV
    csv_filename = f"paper_list_counts_{config.EXAM_ID}_{TIMESTAMP}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)

    print(f"Writing CSV to {csv_path}...")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Arxiv ID", "Extracted Images", "Details"])
        for pid in paper_list: 
            if pid in paper_counts:
                writer.writerow([pid, paper_counts[pid], paper_details[pid]])

    print("--- Done ---")

if __name__ == "__main__":
    main()