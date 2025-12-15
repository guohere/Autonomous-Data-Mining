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

# *** DYNAMIC DATASET NAME (JSONL format) ***
FINAL_DATASET_NAME = f"dataset_DEBUG_{TIMESTAMP}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

# --- DEBUG SETTINGS ---
# Process ALL images to see what the model thinks, even if it's low confidence
DEBUG_THRESHOLD = -1.0  
MAX_PAPERS = 1  # Only process 1 paper for fast debugging

NEGATIVE_KEYWORDS = [
    "plot", "graph", "performance", "error rate", 
    "fidelity", "learning curve", "confusion matrix",
    "architecture overview", "neural network"
]

# --- GATE KNOWLEDGE BASE ---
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
    """Normalizes gate names using the knowledge base."""
    cleaned = []
    if not isinstance(raw_list, list): return []
    
    for item in raw_list:
        g_name = ""
        if isinstance(item, dict):
            g_name = item.get("gate", "Unknown")
        elif isinstance(item, str):
            g_name = item
        
        if g_name:
            g_lower = str(g_name).lower().strip()
            if g_lower in GATE_MAPPING:
                cleaned.append(GATE_MAPPING[g_lower])
            else:
                cleaned.append(str(g_name))
                
    return list(set(cleaned))

def save_debug(entry):
    """Appends debug entry to a list in a JSON file."""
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
    print(f"--- Starting DEBUG Mode ---")
    print(f"--- Log File: {DEBUG_LOG_PATH} ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        # TAKE ONLY THE FIRST PAPER
        paper_list = [line.strip() for line in f if line.strip()][:MAX_PAPERS]

    print(f"--- Processing {len(paper_list)} Paper(s): {paper_list} ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    try:
        for paper_id in tqdm(paper_list, desc="Debugging Papers"):
            
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                print(f"Download failed for {paper_id}")
                continue

            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if len(figures) > 0:
                    tqdm.write(f"   [i] Found {len(figures)} figures. Analyzing ALL...")

                for fig in figures:
                    if not os.path.exists(fig['image_path']):
                        continue

                    # Prep debug entry
                    debug_entry = {
                        "paper_id": paper_id,
                        "figure": f"P{fig['page']}-Fig{fig['figure_number']}",
                        "caption": fig['caption'][:100], # Short preview
                        "status": "PENDING",
                        "score": 0.0,
                        "raw_vision_output": None
                    }

                    # 1. Vision Score
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['score'] = round(real_score, 4)
                    
                    # IGNORE KEYWORDS/SCORE THRESHOLD FOR DEBUGGING
                    # We want to force the model to talk to us
                    
                    # 2. Extract Context
                    descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                    paper_context_str = " ".join(descriptions)

                    # 3. Run VLM Detail Extraction
                    print(f"\n   [>] Asking VLM about Fig {fig['figure_number']} (Score: {real_score:.2f})...")
                    details = vision.extract_details(
                        fig['image_path'], 
                        fig['caption'], 
                        paper_context_str
                    )
                    debug_entry['raw_vision_output'] = details

                    # 4. Check logic (but don't delete, just log)
                    is_circuit = details.get("is_circuit", False)
                    debug_entry['is_circuit_pred'] = is_circuit
                    
                    if is_circuit:
                        debug_entry['status'] = "ACCEPTED"
                        print(f"   [+] ACCEPTED: {details.get('gates', [])}")
                        
                        # Save to dataset
                        cleaned_gates_list = clean_gates(details.get('gates', []))
                        
                        # KEY FIX: Use 'algorithm' instead of 'algorithm_name'
                        algo_name = details.get('algorithm', 'Unknown') 
                        if algo_name == "Unknown":
                            # Fallback check
                            algo_name = details.get('algorithm_name', 'Unknown')

                        entry_data = {
                            "image_id": os.path.basename(fig['image_path']),
                            "arxiv_id": paper_id,
                            "caption": fig['caption'],
                            "quantum_gates": cleaned_gates_list,
                            "quantum_problem": algo_name,
                            "qubit_count": details.get('qubit_count', 0),
                            "analysis_full": details
                        }
                        
                        with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                            json.dump(entry_data, f)
                            f.write('\n')
                    else:
                        debug_entry['status'] = "REJECTED_MODEL_SAID_NO"
                        print(f"   [-] REJECTED: {details.get('reasoning', 'No reasoning')}")

                    save_debug(debug_entry)

            except Exception as e:
                print(f"[Error] {paper_id}: {e}")
            finally:
                pdf_processor.close() 

    finally:
        session.close()
        print(f"\n--- DEBUG DONE ---")
        print(f"Check {DEBUG_LOG_PATH} for full model thoughts.")

if __name__ == "__main__":
    main()