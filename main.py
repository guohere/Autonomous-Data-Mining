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

# --- CONFIGURATION ---
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"

# *** DYNAMIC DATASET NAME (JSONL format for scalability) ***
FINAL_DATASET_NAME = f"dataset_63_{TIMESTAMP}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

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
    print(f"--- Starting Project Exam {config.EXAM_ID} ---")
    print(f"--- Saving Dataset to: {FINAL_DATASET_PATH} ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # Initialize Modules (OCR REMOVED)
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    paper_counts = {} 
    paper_details = {}
    total_extracted = 0
    
    # --- SETUP CSV (Write Header Immediately) ---
    csv_filename = f"paper_list_counts_63_{TIMESTAMP}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)
    
    print(f"--- Tracking Progress in: {csv_path} ---")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        # Columns match Project Requirements
        writer.writerow(["Arxiv ID", "Extracted Images", "Details"])

    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            
            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[Goal Reached] Collected {total_extracted} images.")
                break
            
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                paper_counts[paper_id] = 0
                paper_details[paper_id] = "Download Failed"
                # Record failure in CSV immediately
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0, "Download Failed"])
                continue

            valid_count_this_paper = 0
            current_paper_figs = []
            
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                # LOG: Verify extraction is happening
                if len(figures) > 0:
                    tqdm.write(f"   [i] {paper_id}: Extracted {len(figures)} candidates.")

                for fig in figures:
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
                    
                    # Threshold set to 0.5 as per your last request (was 0.75)
                    if real_score > 0.5:
                        debug_entry['status'] = "ACCEPTED"
                        
                        # 3. Deep Extraction (No OCR)
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        # Extract details using Vision Agent (Smart Reading)
                        details = vision.extract_details(
                            fig['image_path'], 
                            fig['caption'], 
                            paper_context_str
                        )
                        
                        debug_entry['model_output'] = details

                        # --- DATA MAPPING FOR REQUIREMENTS ---
                        # We need 'quantum_gates' (list) and 'quantum_problem' (string)
                        
                        # Helper to safely extract gate list
                        raw_gates = details.get('gates_detected', [])
                        if isinstance(raw_gates, list) and len(raw_gates) > 0 and isinstance(raw_gates[0], dict):
                             # If it returns objects like {'gate': 'H', ...}, extract just the names
                            gates_list = [g.get('gate', 'Unknown') for g in raw_gates]
                        elif isinstance(raw_gates, list):
                            # If it returns simple strings
                            gates_list = raw_gates
                        else:
                            gates_list = []

                        entry_data = {
                            "image_id": entry_key,                 # Filename Key
                            "arxiv_id": paper_id,                  #
                            "page_number": fig['page'],            #
                            "figure_number": fig['figure_number'], #
                            "caption": fig['caption'],
                            
                            # Required Specific Keys:
                            "quantum_gates": gates_list,                             #
                            "quantum_problem": details.get('circuit_type', 'Unknown'), #
                            
                            "descriptions": descriptions,          #
                            "text_position": positions,            #
                            
                            # Extra useful data
                            "analysis_full": details,
                            "hybrid_score": real_score
                        }

                        # --- OPTIMIZED SAVING (JSONL) ---
                        try:
                            with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                                json.dump(entry_data, f, ensure_ascii=False)
                                f.write('\n') 
                        except Exception as e:
                            print(f"Error Saving JSONL: {e}")
                        # --------------------------------

                        valid_count_this_paper += 1
                        total_extracted += 1
                        current_paper_figs.append(f"P{fig['page']}-Fig{fig['figure_number']}({real_score:.2f})")
                        
                        tqdm.write(f"   [+] VALID HIT: {entry_key}")
                        tqdm.write(f"       Paper Stats: {valid_count_this_paper} found | Total Global: {total_extracted}")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        # LOG: Show why it failed
                        tqdm.write(f"   [-] REJECTED: {fig['figure_number']} (Score: {real_score:.4f})")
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
            
            # --- INCREMENTAL CSV UPDATE ---
            # Saves the row immediately after finishing the paper
            try:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, valid_count_this_paper, paper_details[paper_id]])
            except Exception as e:
                print(f"CSV Update Error: {e}")
            
            if valid_count_this_paper > 0:
                tqdm.write(f"[Finished Paper] {paper_id}: Added +{valid_count_this_paper} images.")

    finally:
        session.close()
        print(f"--- Done. Final Dataset: {FINAL_DATASET_PATH} ---")
        print(f"--- Final CSV Log: {csv_path} ---")

if __name__ == "__main__":
    main()