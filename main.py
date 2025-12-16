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
from src.caption_matcher import CaptionMatcher

# --- CONFIGURATION ---
# Use your actual Exam ID here for the file requirement
EXAM_ID = "123456" 
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

# Logs
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"
FINAL_DATASET_NAME = f"dataset_{TIMESTAMP}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

# --- CRITICAL TUNING ---
# Lowered from 0.80 to 0.65 because we removed the text-bonus.
# We trust the second step (extraction) to filter out bad images.
VISION_THRESHOLD = 0.65 

NEGATIVE_KEYWORDS = [
    "plot", "graph", "performance", "error rate", 
    "fidelity", "learning curve", "confusion matrix",
    "architecture overview", "neural network", "heatmap",
    "bloch sphere", "schematic view of the setup"
]

GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H", "cnot": "CNOT", "cx": "CNOT", 
    "controlled-x": "CNOT", "controlled-not": "CNOT", "paulix": "X", "x-gate": "X", "x": "X", 
    "not": "X", "pauliy": "Y", "y-gate": "Y", "y": "Y", "pauliz": "Z", "z-gate": "Z", "z": "Z", 
    "phase-flip": "Z", "measure": "Measurement", "measurement": "Measurement", "meter": "Measurement", 
    "m": "Measurement", "toffoli": "Toffoli", "ccx": "Toffoli", "swap": "SWAP", "s": "S", 
    "s-gate": "S", "s†": "S_dag", "t": "T", "t-gate": "T", "t†": "T_dag", "rx": "Rx", "ry": "Ry", "rz": "Rz"
}

def clean_gates(raw_list):
    """
    Normalizes gate names to a standard set.
    """
    cleaned = []
    if not isinstance(raw_list, list): return []
    for item in raw_list:
        g_name = ""
        # Handle cases where model outputs dicts like {'gate': 'H'} or just strings
        if isinstance(item, dict): g_name = item.get("gate", str(item))
        elif isinstance(item, str): g_name = item
        
        if g_name:
            # Remove basic noise
            g_clean = str(g_name).strip().replace("gate", "").strip()
            g_lower = g_clean.lower()
            
            if g_lower in GATE_MAPPING: 
                cleaned.append(GATE_MAPPING[g_lower])
            elif len(g_clean) < 15 and " " not in g_clean: 
                # Keep custom gates if they look like code (e.g. "U3")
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
        paper_list = [line.strip() for line in f if line.strip()][:10]
        
    print(f"--- Processing {len(paper_list)} papers ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    pdf_processor = None
    caption_matcher = None

    # Setup Requests
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # CSV for Grading Requirements
    # Naming convention: paper_list_counts_<exam ID>.csv
    csv_filename = f"paper_list_counts_{EXAM_ID}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)
    
    print(f"--- Tracking Progress in: {csv_path} ---")
    # Initialize CSV if new
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Arxiv ID", "Extracted Images", "Details"])

    total_extracted = 0

    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[GOAL REACHED] Collected {total_extracted} images.")
                break

            # 1. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0, "Download Failed"])
                continue

            valid_count_this_paper = 0
            current_paper_figs = []
            
            # Initialize Per-Paper Processors
            caption_matcher = CaptionMatcher(pdf_path)
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                
                # 2. Extract Figures (YOLO / PDFMiner)
                raw_figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if not raw_figures: 
                    # Log zero if no figures found
                    with open(csv_path, 'a', newline='') as f:
                         csv.writer(f).writerow([paper_id, 0, "No raw figures found"])
                    continue
                
                # Group by page for caption matching
                figures_by_page = {}
                for fig in raw_figures:
                    p = fig['page']
                    if p not in figures_by_page: figures_by_page[p] = []
                    figures_by_page[p].append(fig)

                confirmed_figures = []
                
                # 3. Match Captions & Rename
                for page_num, yolo_figs in figures_by_page.items():
                    text_figs = caption_matcher.get_figures_on_page(page_num - 1) 
                    
                    for i, fig in enumerate(yolo_figs):
                        # Simple heuristic: Match YOLO box i to Text Caption i on the same page
                        if i < len(text_figs):
                            true_num = text_figs[i]['number']
                            fig['figure_number'] = true_num
                            fig['caption'] = text_figs[i]['caption'] # Ensure caption is attached
                            
                            # Rename file to match requirements
                            clean_id = paper_id.replace("arXiv:", "")
                            new_name = f"{clean_id}_p{page_num}_fig{true_num}.png"
                            new_path = os.path.join(os.path.dirname(fig['image_path']), new_name)
                            
                            if fig['image_path'] != new_path:
                                try:
                                    shutil.move(fig['image_path'], new_path)
                                    fig['image_path'] = new_path
                                except: pass
                            
                            confirmed_figures.append(fig)

                processed_paths = set() 

                # 4. Vision Pipeline
                for fig in confirmed_figures:
                    if total_extracted >= config.TARGET_IMAGES: break
                    if not os.path.exists(fig['image_path']): continue
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    debug_entry = { "paper_id": paper_id, "figure": f"P{fig['page']}-Fig{fig['figure_number']}", "status": "PENDING" }

                    # B. Vision Classification (The Gatekeeper)
                    # Returns float 0.0 - 1.0 based strictly on visual features
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > VISION_THRESHOLD:
                        # C. Text Mining (Context Retrieval)
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        # D. Hybrid RAG Extraction (The Expert)
                        # Extracts details using Image + Caption + Paper Text
                        details = vision.extract_details(fig['image_path'], fig['caption'], paper_context_str)
                        debug_entry['model_output'] = details
                        
                        # Logic Check: Did the model change its mind during detailed inspection?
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

                        # Build Final Dataset Entry
                        entry_data = {
                            "image_id": entry_key,
                            "arxiv_id": paper_id,
                            "vision_score": real_score,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "caption": fig['caption'],
                            "quantum_gates": cleaned_gates_list,
                            "quantum_problem": algo_name,
                            "descriptions": descriptions,
                            "text_position": positions,
                            "analysis_full": details,
                        }

                        # Save Immediately (Stream)
                        try:
                            with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                                json.dump(entry_data, f, ensure_ascii=False)
                                f.write('\n') 
                        except Exception as e: print(f"Error Saving JSONL: {e}")

                        valid_count_this_paper += 1
                        total_extracted += 1
                        current_paper_figs.append(f"P{fig['page']}F{fig['figure_number']}({real_score:.2f})")
                        tqdm.write(f"   [+] HIT ({total_extracted}/{config.TARGET_IMAGES}): {entry_key}")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)

                # Log paper result to CSV
                details_str = "; ".join(current_paper_figs) if current_paper_figs else "None"
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, valid_count_this_paper, details_str])
                
                if valid_count_this_paper > 0:
                    tqdm.write(f"[Finished Paper] {paper_id}: Added +{valid_count_this_paper} images.")

            except Exception as e:
                print(f"[Error Processing Paper] {paper_id}: {e}")
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0, f"Error: {str(e)}"])
            
            finally:
                if pdf_processor: pdf_processor.close()
                if caption_matcher: caption_matcher.close()

    finally:
        session.close()
        print(f"--- Done. Final Dataset: {FINAL_DATASET_PATH} ---")
        print(f"--- Final CSV Log: {csv_path} ---")

if __name__ == "__main__":
    main()