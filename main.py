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

# *** DYNAMIC DATASET NAME (JSONL format for scalability) ***
# We use .jsonl (JSON Lines) to allow appending data instantly without re-writing the whole file.
FINAL_DATASET_NAME = f"dataset_63_{TIMESTAMP}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

NEGATIVE_KEYWORDS = [
    "plot", "graph", "performance", "error rate", 
    "fidelity", "learning curve", "confusion matrix",
    "architecture overview", "neural network"
]

def save_debug(entry):
    """Saves debug logs. We keep this as a standard list dump for readability, 
    as debug logs are usually smaller than the main dataset."""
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
    print(f"--- Starting Project Exam {config.EXAM_ID} ---")
    print(f"--- Saving Dataset to: {FINAL_DATASET_PATH} ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    ocr = OCRAgent()          
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    paper_counts = {} 
    paper_details = {}
    total_extracted = 0
    
    try:
        # TQDM tracks the progress of papers
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            
            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[Goal Reached] Collected {total_extracted} images.")
                break
            
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                paper_counts[paper_id] = 0
                paper_details[paper_id] = "Download Failed"
                continue

            valid_count_this_paper = 0
            current_paper_figs = []
            
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                for fig in figures:
                    # CRITICAL SAFETY CHECK
                    if not os.path.exists(fig['image_path']):
                        continue

                    debug_entry = {
                        "paper_id": paper_id,
                        "figure": f"P{fig['page']}-Fig{fig['figure_number']}",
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

                    # 2. Vision Score
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > 0.75:
                        debug_entry['status'] = "ACCEPTED"
                        
                        # 3. Deep Extraction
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
                        
                        debug_entry['model_output'] = details

                        # Construct the data entry
                        entry_data = {
                            "image_id": entry_key,
                            "arxiv_id": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "caption": fig['caption'],
                            "analysis": details,
                            "ocr_text": ocr_text,
                            "descriptions": descriptions, 
                            "text_position": positions,  
                            "hybrid_score": real_score
                        }

                        # --- OPTIMIZED SAVING (JSONL) ---
                        # Append mode 'a' ensures we don't rewrite the whole file every time.
                        # This is critical for scalability.
                        try:
                            with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                                json.dump(entry_data, f, ensure_ascii=False)
                                f.write('\n') # Newline separates entries
                        except Exception as e:
                            print(f"Error Saving JSONL: {e}")
                        # --------------------------------

                        valid_count_this_paper += 1
                        total_extracted += 1
                        current_paper_figs.append(f"P{fig['page']}-Fig{fig['figure_number']}({real_score:.2f})")
                        
                        # LOG: Immediate feedback
                        tqdm.write(f"   [+] VALID HIT: {entry_key}")
                        tqdm.write(f"       Paper Stats: {valid_count_this_paper} found | Total Global: {total_extracted}")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)

            except Exception as e:
                print(f"[Error] {paper_id}: {e}")
                paper_counts[paper_id] = 0
            finally:
                pdf_processor.close() 

            paper_counts[paper_id] = valid_count_this_paper
            paper_details[paper_id] = "; ".join(current_paper_figs) if current_paper_figs else "None"
            
            # Summary log after finishing a paper
            if valid_count_this_paper > 0:
                tqdm.write(f"[Finished Paper] {paper_id}: Added +{valid_count_this_paper} images.")

    finally:
        session.close()

    # CSV Generation
    csv_filename = f"paper_list_counts_63_{TIMESTAMP}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)

    print(f"Writing CSV to {csv_path}...")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Arxiv ID", "Extracted Images", "Details"])
        for pid in paper_list: 
            if pid in paper_counts:
                writer.writerow([pid, paper_counts[pid], paper_details[pid]])

    print(f"--- Done. Final Dataset: {FINAL_DATASET_PATH} ---")

if __name__ == "__main__":
    main()