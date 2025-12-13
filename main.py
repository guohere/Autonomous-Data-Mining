import csv
import json
import os
import requests
from datetime import datetime
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor     # Visual Cropping
from src.vision_agent import VisionAgent      # VLM Analysis
from src.text_miner import TextMiner          # <--- RE-ADDED
from src.pdf_processor import PDFProcessor    # <--- RE-ADDED (Need this for full_text)

# --- CONFIGURATION ---
DEBUG_LOG_PATH = "debug_log.json"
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
    print("--- Starting Project Exam 63 (Full Pipeline: Vision + Text Mining) ---")
    
    # 1. Load Resources
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # 2. Resume Capability
    dataset = {}
    if os.path.exists(config.FINAL_JSON_PATH):
        with open(config.FINAL_JSON_PATH, 'r') as f:
            dataset = json.load(f)
    
    # Check what we already have (using arxiv_id or arxiv_number)
    already_mined_ids = set()
    for item in dataset.values():
        pid = item.get('arxiv_number') or item.get('arxiv_id')
        if pid: already_mined_ids.add(pid)
        
    print(f"[Resume] Found {len(already_mined_ids)} papers already completed.")

    # 3. Initialize Modules
    extractor = FigureExtractor() # LayoutParser (Images)
    vision = VisionAgent()        # Qwen2-VL (Analysis)
    miner = TextMiner()           # Regex (Context)
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    paper_counts = {} 
    paper_details = {}
    total_extracted = len(dataset)
    paper_list_test = paper_list[50: 90]
    try:
        for paper_id in tqdm(paper_list_test, desc="Processing Papers"):
            
            if total_extracted >= config.TARGET_IMAGES:
                break

            if paper_id in already_mined_ids:
                continue 
            
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                paper_counts[paper_id] = 0
                paper_details[paper_id] = "Download Failed"
                continue

            valid_count = 0
            current_paper_figs = []
            
            # Initialize Text Processor for this paper
            # We need this to get 'full_text' for the miner
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                # A. Get Full Text (for Mining)
                full_text = pdf_processor.get_full_text()
                
                # B. Get Figures (Visual Crop)
                figures = extractor.extract_figures(pdf_path, "./extracted_figures")
                
                for fig in figures:
                    debug_entry = {
                        "paper_id": paper_id,
                        "figure": f"Fig {fig['figure_number']}",
                        "status": "REJECTED",
                        "model_output": ""
                    }

                    # C. Fast Caption Filter
                    caption_lower = fig['caption'].lower()
                    if any(k in caption_lower for k in NEGATIVE_KEYWORDS):
                        debug_entry['status'] = "REJECTED_KEYWORD"
                        save_debug(debug_entry)
                        try: os.remove(fig['image_path']) 
                        except: pass
                        continue

                    # D. VLM Analysis
                    analysis = vision.analyze_circuit(fig['image_path'], fig['caption'])
                    debug_entry['model_output'] = analysis.get('raw_text', str(analysis))
                    
                    if analysis.get('is_circuit', False):
                        debug_entry['status'] = "ACCEPTED"
                        
                        # --- TEXT MINING STEP ---
                        # Now that we know it's a circuit, let's mine the text!
                        # fig['figure_number'] corresponds to the index (1, 2, 3...)
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        
                        entry_key = os.path.basename(fig['image_path'])
                        
                        dataset[entry_key] = {
                            "arxiv_id": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "caption": fig['caption'],
                            
                            # Vision Results
                            "analysis": analysis,
                            
                            # Text Mining Results
                            "descriptions": descriptions,   # <--- The context snippets
                            "text_positions": positions,    # <--- Character indices
                            
                            "hybrid_score": analysis.get('confidence', 1.0)
                        }
                        
                        valid_count += 1
                        total_extracted += 1
                        current_paper_figs.append(f"Fig{fig['figure_number']}({analysis.get('algorithm', 'Unknown')})")
                        
                        with open(config.FINAL_JSON_PATH, 'w') as f:
                            json.dump(dataset, f, indent=4)
                    else:
                        debug_entry['status'] = "REJECTED_VLM"
                        try: os.remove(fig['image_path']) 
                        except: pass

                    save_debug(debug_entry)

            except Exception as e:
                print(f"[Error] {paper_id}: {e}")
                paper_counts[paper_id] = 0
            finally:
                # Cleanup text processor
                pdf_processor.close() 

            paper_counts[paper_id] = valid_count
            paper_details[paper_id] = "; ".join(current_paper_figs) if current_paper_figs else "None"
            
            if valid_count > 0:
                tqdm.write(f"[Status] {paper_id}: Found {valid_count} circuits.")

    finally:
        session.close()

    # Final CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    csv_filename = f"paper_list_counts_{config.EXAM_ID}_{timestamp}.csv"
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