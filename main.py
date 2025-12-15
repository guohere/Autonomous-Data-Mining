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

# --- NEW: GATE KNOWLEDGE BASE ---
# Maps various VLM outputs to standard canonical names
GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H",
    "cnot": "CNOT", "cx": "CNOT", "controlled-x": "CNOT", "controlled-not": "CNOT",
    "paulix": "X", "x-gate": "X", "x": "X", "not": "X",
    "pauliy": "Y", "y-gate": "Y", "y": "Y",
    "pauliz": "Z", "z-gate": "Z", "z": "Z", "phase-flip": "Z",
    "measure": "Measurement", "measurement": "Measurement", "meter": "Measurement", "m": "Measurement",
    "toffoli": "Toffoli", "ccx": "Toffoli",
    "swap": "SWAP",
    "s": "S", "s-gate": "S", "s†": "S_dag",
    "t": "T", "t-gate": "T", "t†": "T_dag",
    "rx": "Rx", "ry": "Ry", "rz": "Rz"
}

def clean_gates(raw_list):
    """
    Normalizes gate names using the knowledge base.
    Handles both ["H", "CNOT"] and [{"gate": "H"}, ...] formats.
    """
    cleaned = []
    if not isinstance(raw_list, list): return []
    
    for item in raw_list:
        # Extract string from Dict or String
        g_name = ""
        if isinstance(item, dict):
            g_name = item.get("gate", "Unknown")
        elif isinstance(item, str):
            g_name = item
        
        # Normalize
        if g_name:
            g_lower = str(g_name).lower().strip()
            if g_lower in GATE_MAPPING:
                cleaned.append(GATE_MAPPING[g_lower])
            else:
                # Keep original if not in map, but capitalize for consistency
                cleaned.append(str(g_name))
                
    return list(set(cleaned)) # Remove duplicates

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

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    paper_counts = {} 
    paper_details = {}
    total_extracted = 0
    
    # --- SETUP CSV ---
    csv_filename = f"paper_list_counts_63_{TIMESTAMP}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)
    
    print(f"--- Tracking Progress in: {csv_path} ---")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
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
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0, "Download Failed"])
                continue

            valid_count_this_paper = 0
            current_paper_figs = []
            
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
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

                    # 2. Vision Score (Fast Pass)
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > 0.5:
                        
                        # 3. Deep Extraction & Logic Check
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        # Run VLM
                        details = vision.extract_details(
                            fig['image_path'], 
                            fig['caption'], 
                            paper_context_str
                        )
                        debug_entry['model_output'] = details
                        
                        # --- NEW: LOGICAL VALIDATION CHECK ---
                        # If VLM says "is_circuit": false, we reject it even if score was high.
                        # This filters out plots that looked like circuits to the small model.
                        if details.get("is_circuit") is False:
                            debug_entry['status'] = "REJECTED_LOGIC_CHECK"
                            tqdm.write(f"   [-] REJECTED (Logic): {fig['figure_number']} - Model says: {details.get('reasoning', 'Not a circuit')}")
                            try: os.remove(fig['image_path'])
                            except: pass
                            save_debug(debug_entry)
                            continue 
                        # -------------------------------------

                        debug_entry['status'] = "ACCEPTED"

                        # --- NEW: USE CLEAN_GATES ---
                        raw_gates = details.get('gates_detected', [])
                        cleaned_gates_list = clean_gates(raw_gates)

                        entry_data = {
                            "image_id": entry_key,
                            "arxiv_id": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "caption": fig['caption'],
                            
                            # Mapped Data
                            "quantum_gates": cleaned_gates_list,
                            "quantum_problem": details.get('algorithm', 'Unknown'), # Matches 'algorithm' key from new prompt
                            "qubit_count": details.get('qubit_count', 0),
                            
                            "descriptions": descriptions,
                            "text_position": positions,
                            "analysis_full": details,
                            "hybrid_score": real_score
                        }

                        # Save JSONL
                        try:
                            with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                                json.dump(entry_data, f, ensure_ascii=False)
                                f.write('\n') 
                        except Exception as e:
                            print(f"Error Saving JSONL: {e}")

                        valid_count_this_paper += 1
                        total_extracted += 1
                        current_paper_figs.append(f"P{fig['page']}-Fig{fig['figure_number']}({real_score:.2f})")
                        
                        tqdm.write(f"   [+] VALID HIT: {entry_key}")
                        tqdm.write(f"       Paper Stats: {valid_count_this_paper} found | Total Global: {total_extracted}")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        # tqdm.write(f"   [-] REJECTED: {fig['figure_number']} (Score: {real_score:.4f})")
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
            
            # Incremental CSV Update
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