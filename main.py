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
from src.caption_matcher import CaptionMatcher  # <--- NEW IMPORT

# --- CONFIGURATION ---
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")
DEBUG_LOG_PATH = f"debug_log_FULL_{TIMESTAMP}.json"

# *** DYNAMIC DATASET NAME (JSONL format) ***
FINAL_DATASET_NAME = f"dataset_full_{TIMESTAMP}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

# *** CALIBRATED THRESHOLD ***
# 0.40 = Rejects Physics Plots (Score ~0.35) | Accepts Noisy Circuits (Score ~0.50)
VISION_THRESHOLD = 0.40 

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
    print(f"--- Starting FULL PIPELINE ---")
    print(f"--- Dataset Output: {FINAL_DATASET_PATH} ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        # Load first 10 for trial, or remove [:10] for full run
        paper_list = [line.strip() for line in f if line.strip()][:10]
        
    print(f"--- Processing {len(paper_list)} papers ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # CSV Logging Setup
    csv_filename = f"run_log_{TIMESTAMP}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)
    
    print(f"--- Tracking Progress in: {csv_path} ---")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Arxiv ID", "Extracted Images", "Details"])

    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            
            # 1. Download Paper
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0, "Download Failed"])
                continue

            valid_count_this_paper = 0
            current_paper_figs = []
            
            # 2. Initialize Helpers for this PDF
            caption_matcher = CaptionMatcher(pdf_path)
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                
                # 3. Raw YOLO Extraction
                raw_figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if not raw_figures:
                    continue
                
                # --- DOUBLE CONFIRMATION LOGIC ---
                # Group YOLO figs by page
                figures_by_page = {}
                for fig in raw_figures:
                    p = fig['page']
                    if p not in figures_by_page: figures_by_page[p] = []
                    figures_by_page[p].append(fig)

                confirmed_figures = []

                for page_num, yolo_figs in figures_by_page.items():
                    # Get Text Ground Truth (PyMuPDF uses 0-index usually, extractor uses 1-index)
                    # Adjust index if necessary based on your extractor's behavior
                    text_figs = caption_matcher.get_figures_on_page(page_num - 1) 
                    
                    # Sort YOLO figs top-to-bottom (assuming list order approximates this or rely on bbox)
                    # For safety, you might want to sort yolo_figs by bbox[1] if available
                    
                    for i, fig in enumerate(yolo_figs):
                        # Match 1st image to 1st text caption, 2nd to 2nd...
                        if i < len(text_figs):
                            # OVERWRITE NUMBER with text-confirmed number
                            true_num = text_figs[i]['number']
                            fig['figure_number'] = true_num
                            
                            # RENAME FILE to match true number (Avoids P5_Fig0.png generic names)
                            old_path = fig['image_path']
                            new_name = f"{paper_id}_p{page_num}_fig{true_num}.png"
                            new_path = os.path.join(os.path.dirname(old_path), new_name)
                            
                            if old_path != new_path:
                                try:
                                    shutil.move(old_path, new_path)
                                    fig['image_path'] = new_path
                                except: pass
                        
                        confirmed_figures.append(fig)

                # --- MAIN PROCESSING LOOP ---
                if len(confirmed_figures) > 0:
                    tqdm.write(f"   [i] {paper_id}: Processing {len(confirmed_figures)} confirmed figures.")

                processed_paths = set() # Avoid duplicates

                for fig in confirmed_figures:
                    if not os.path.exists(fig['image_path']): continue
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    debug_entry = {
                        "paper_id": paper_id,
                        "figure": f"P{fig['page']}-Fig{fig['figure_number']}",
                        "status": "PENDING",
                        "confidence": 0.0
                    }

                    # A. Keyword Filter
                    caption_lower = fig['caption'].lower()
                    if any(k in caption_lower for k in NEGATIVE_KEYWORDS):
                        debug_entry['status'] = "REJECTED_KEYWORD"
                        save_debug(debug_entry)
                        try: os.remove(fig['image_path'])
                        except: pass
                        continue

                    # B. Vision Score (Hybrid)
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > VISION_THRESHOLD:
                        
                        # C. Deep Extraction
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        details = vision.extract_details(
                            fig['image_path'], 
                            fig['caption'], 
                            paper_context_str
                        )
                        debug_entry['model_output'] = details
                        
                        # D. Logic Gate Check
                        if details.get("is_circuit") is False:
                            debug_entry['status'] = "REJECTED_LOGIC_CHECK"
                            try: os.remove(fig['image_path'])
                            except: pass
                            save_debug(debug_entry)
                            continue 

                        debug_entry['status'] = "ACCEPTED"

                        # E. Data Prep
                        raw_gates = details.get('gates', [])
                        cleaned_gates_list = clean_gates(raw_gates)
                        algo_name = details.get('algorithm', 'Unknown')

                        entry_data = {
                            "image_id": entry_key,
                            "arxiv_id": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "hybrid_score": real_score,
                            "caption": fig['caption'],
                            "quantum_gates": cleaned_gates_list,
                            "quantum_problem": algo_name,
                            "qubit_count": details.get('qubit_count', 0),
                            "descriptions": descriptions,
                            "text_position": positions,
                            "analysis_full": details,
                        }

                        # F. Save to JSONL
                        try:
                            with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                                json.dump(entry_data, f, ensure_ascii=False)
                                f.write('\n') 
                        except Exception as e:
                            print(f"Error Saving JSONL: {e}")

                        valid_count_this_paper += 1
                        # NEW LOG FORMAT: PageX_FigY
                        current_paper_figs.append(f"Page{fig['page']}_Fig{fig['figure_number']}({real_score:.2f})")
                        tqdm.write(f"   [+] HIT: Page{fig['page']}-Fig{fig['figure_number']} ({algo_name})")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)

            except Exception as e:
                print(f"[Error] {paper_id}: {e}")
            finally:
                pdf_processor.close()
                caption_matcher.close()

            # CSV Update
            details_str = "; ".join(current_paper_figs) if current_paper_figs else "None"
            try:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, valid_count_this_paper, details_str])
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