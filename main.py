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
EXAM_ID = config.EXAM_ID
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

# Logs
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"
FINAL_DATASET_NAME = f"dataset_{EXAM_ID}.json"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

VISION_THRESHOLD = 0.25 

GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H", "cnot": "CNOT", "cx": "CNOT", 
    "controlled-x": "CNOT", "controlled-not": "CNOT", "paulix": "X", "x-gate": "X", "x": "X", 
    "not": "X", "pauliy": "Y", "y-gate": "Y", "y": "Y", "pauliz": "Z", "z-gate": "Z", "z": "Z", 
    "phase-flip": "Z", "measure": "Measurement", "measurement": "Measurement", "meter": "Measurement", 
    "m": "Measurement", "toffoli": "Toffoli", "ccx": "Toffoli", "swap": "SWAP", "s": "S", 
    "s-gate": "S", "s†": "S_dag", "t": "T", "t-gate": "T", "t†": "T_dag", "rx": "Rx", "ry": "Ry", "rz": "Rz"
}

def clean_gates(raw_list):
    """Normalizes gate names to a standard set."""
    cleaned = []
    if not isinstance(raw_list, list): return []
    for item in raw_list:
        g_name = ""
        if isinstance(item, dict): g_name = item.get("gate", str(item))
        elif isinstance(item, str): g_name = item
        
        if g_name:
            g_clean = str(g_name).strip().replace("gate", "").strip()
            g_lower = g_clean.lower()
            
            if g_lower in GATE_MAPPING: 
                cleaned.append(GATE_MAPPING[g_lower])
            elif len(g_clean) < 15 and " " not in g_clean: 
                cleaned.append(g_clean)
                
    return list(set(cleaned))

def save_debug(entry):
    """Appends debug info to a JSON list safely."""
    if not os.path.exists(DEBUG_LOG_PATH):
        with open(DEBUG_LOG_PATH, 'w') as f: json.dump([entry], f, indent=4)
    else:
        try:
            with open(DEBUG_LOG_PATH, 'r+') as f:
                data = json.load(f)
                data.append(entry)
                f.seek(0)
                json.dump(data, f, indent=4)
        except: pass

def main():
    print(f"--- Starting FULL PIPELINE ---")
    print(f"--- Dataset Output: {FINAL_DATASET_PATH} ---")
    print(f"--- Target Goal: {config.TARGET_IMAGES} Images ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]
        
    print(f"--- Processing {len(paper_list)} papers ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    pdf_processor = None
    
    # Setup Requests
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # CSV for Grading Requirements
    csv_filename = f"paper_list_counts_{EXAM_ID}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)
    
    # Initialize CSV with just the two required columns (Source 63)
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Arxiv ID", "Extracted Images"])

    # Load existing dataset if we are resuming to ensure "Main Key" structure is maintained
    full_dataset = {}
    if os.path.exists(FINAL_DATASET_PATH):
        try:
            with open(FINAL_DATASET_PATH, 'r') as f:
                full_dataset = json.load(f)
        except:
            full_dataset = {}

    total_extracted = len(full_dataset)
    processed_papers = set() # Track papers to handle the "blank" requirement later

    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            processed_papers.add(paper_id)

            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[GOAL REACHED] Collected {total_extracted} images.")
                break

            # 1. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0]) # "set value to zero" (Source 65)
                continue

            valid_count_this_paper = 0
            
            # Initialize Per-Paper Processor for Full Text mining later
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                
                # 2. Extract Figures
                confirmed_figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if not confirmed_figures: 
                    with open(csv_path, 'a', newline='') as f:
                         csv.writer(f).writerow([paper_id, 0])
                    continue
                
                processed_paths = set() 

                # 3. Vision Pipeline
                for fig in confirmed_figures:
                    if total_extracted >= config.TARGET_IMAGES: break
                    if not os.path.exists(fig['image_path']): continue
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    debug_entry = { "paper_id": paper_id, "figure": f"P{fig['page']}-Fig{fig['figure_number']}", "status": "PENDING" }

                    # B. Vision Classification
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > VISION_THRESHOLD:
                        # C. Text Mining
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        filename_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        # D. Hybrid RAG Extraction
                        details = vision.extract_details(fig['image_path'], fig['caption'], paper_context_str)
                        debug_entry['model_output'] = details
                        
                        if details.get("is_circuit") is False:
                            debug_entry['status'] = "REJECTED_LOGIC_CHECK"
                            try: os.remove(fig['image_path'])
                            except: pass
                            save_debug(debug_entry)
                            continue 

                        debug_entry['status'] = "ACCEPTED"
                        
                        # Post-Processing
                        raw_gates = details.get('gates', [])
                        cleaned_gates_list = clean_gates(raw_gates)
                        algo_name = details.get('algorithm', 'Unknown')

                        # Build Final Dataset Value (Dictionary) according to Source 67, 68, 72-75
                        entry_value = {
                            "arxiv number": paper_id,
                            "page number": fig['page'],
                            "figure number": fig['figure_number'],
                            "quantum gates": cleaned_gates_list,
                            "quantum problem": algo_name,
                            "descriptions": descriptions,
                            "text positions": positions 
                        }

                        # Add to Main Dictionary (Key is Filename)
                        full_dataset[filename_key] = entry_value

                        # Save Incrementally (Overwrite full JSON to keep it valid)
                        try:
                            with open(FINAL_DATASET_PATH, 'w', encoding='utf-8') as f:
                                json.dump(full_dataset, f, indent=4, ensure_ascii=False)
                        except Exception as e: print(f"Error Saving JSON: {e}")

                        valid_count_this_paper += 1
                        total_extracted += 1
                        tqdm.write(f"   [+] HIT ({total_extracted}/{config.TARGET_IMAGES}): {filename_key}")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)

                # Log paper result to CSV (Incremental)
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, valid_count_this_paper])
                
                if valid_count_this_paper > 0:
                    tqdm.write(f"[Finished Paper] {paper_id}: Added +{valid_count_this_paper} images.")

            except Exception as e:
                print(f"[Error Processing Paper] {paper_id}: {e}")
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0])
            
            finally:
                if pdf_processor: pdf_processor.close()
        
        # FINAL STEP: Fill CSV for papers NOT looked into (Source 64)
        remaining_papers = [p for p in paper_list if p not in processed_papers]
        if remaining_papers:
            print(f"Writing {len(remaining_papers)} skipped papers to CSV as blank...")
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                for p_id in remaining_papers:
                    writer.writerow([p_id, ""]) # Blank value required

    finally:
        session.close()
        print(f"--- Done. Final Dataset: {FINAL_DATASET_PATH} ---")
        print(f"--- Final CSV Log: {csv_path} ---")

if __name__ == "__main__":
    main()