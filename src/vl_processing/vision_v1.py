import csv
import os
import sys
import json
import time
import random
import shutil
from datetime import datetime
from tqdm import tqdm
from sentence_transformers import util

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
project_root = os.path.dirname(parent_dir)

# --- IMPORTS ---
from utils import QuantumPaperParser, load_arxiv_papers, download_arxiv_paper
from quantum_analysis import QuantumKnowledgeBase
from ai_judge import CircuitJudge
from vision_agent import VisionAgent

# --- CONFIGURATION ---
EXAM_ID = "63"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

# Files
PAPER_LIST_FILE = os.path.join(project_root, "paper_list_63.txt")

FINAL_IMAGES_DIR = os.path.join(project_root, f"images_{EXAM_ID}")
FINAL_DATASET_FILE = os.path.join(project_root, f"dataset_{EXAM_ID}.json")


CSV_OUTPUT_FILE = os.path.join(project_root, f"paper_list_{EXAM_ID}_{TIMESTAMP}.csv")

# Batch Control
START_INDEX = 0
END_INDEX = 100  

def update_csv_log(csv_path, paper_id, count, locations=""):
    """Appends the result to the CSV file with 3 columns."""
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            # New Header with Locations
            writer.writerow(["Arxiv ID", "Extracted Images", "Circuit Locations"])
        writer.writerow([paper_id, count, locations])

def load_or_create_dataset():
    """Loads existing JSON dataset if resuming, else returns empty dict."""
    if os.path.exists(FINAL_DATASET_FILE):
        try:
            with open(FINAL_DATASET_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_dataset(dataset):
    """Saves the global dataset to JSON."""
    with open(FINAL_DATASET_FILE, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4)

def main():

    if not os.path.exists(FINAL_IMAGES_DIR):
        os.makedirs(FINAL_IMAGES_DIR)
        print(f"[System] Created final image folder: {FINAL_IMAGES_DIR}")

    # 1. Initialize AI Engines
    print("[System] Initializing Text AI Judge...")
    kb_engine = QuantumKnowledgeBase()
    judge = CircuitJudge(threshold=0.25) # Set your threshold here
    vision_brain = VisionAgent()

    # 2. Load Paper List
    if not os.path.exists(PAPER_LIST_FILE):
        print(f"[Error] File not found: {PAPER_LIST_FILE}")
        return

    all_papers = load_arxiv_papers(PAPER_LIST_FILE)
    if not all_papers:
        print("No papers found.")
        return

    # Apply Batch Slicing
    target_papers = all_papers[START_INDEX:END_INDEX] if END_INDEX else all_papers[START_INDEX:]
    print(f"[System] Processing {len(target_papers)} papers...\n")

    global_dataset = load_or_create_dataset()
    total_circuits_collected = len(global_dataset)
    
    # 3. Main Loop
    with tqdm(total=len(target_papers), desc="Processing", unit="paper") as pbar:
        
        for paper_id in target_papers:
            # A. Download (Uses the cache check internally)
            pdf_path = download_arxiv_paper(paper_id)
            
            if not pdf_path:
                update_csv_log(CSV_OUTPUT_FILE, paper_id, 0, "Download Failed")
                pbar.update(1) 
                continue

            valid_circuit_count = 0
            location_tags = [] # Stores "Pg1_Fig2"
            
            try:
                parser = QuantumPaperParser(pdf_path, paper_id, kb_engine)
                
                # C. Extract Metadata & Text-Based Filter
                raw_metadata, clean_text = parser.extract_metadata()
                # If you want to use vision, you must extract images FIRST
                saved_figures_map = parser.extract_figures() 
                
                final_metadata = []
                if len(clean_text) < 500:
                    pbar.write(f"[CRITICAL] {paper_id}: Text is empty/too short! ({len(clean_text)} chars). Download might be corrupt.")
                # Check if we are finding captions
                if len(raw_metadata) == 0:
                    pbar.write(f"[CRITICAL] {paper_id}: Found 0 captions. Regex issue in utils.py?")
                else:
                    pbar.write(f"[Debug] {paper_id}: Found {len(raw_metadata)} captions.")

                for item in raw_metadata:
                    caption = item.get('caption_text', '').strip()
                    fig_num = item.get('figure_number')

                    if len(caption) < 10: 
                        continue
                    
                    caption_emb = judge.model.encode(caption, convert_to_tensor=True)
                    text_score = util.cos_sim(judge.anchor_embedding, caption_emb).item()
                    
                    # --- 2. Decision Logic ---
                    is_kept = False
                    
                    hybrid_score = text_score # Default to text score if vision fails
                    if text_score > 0.15:
                        pbar.write(f"   [Check] Fig{fig_num} | Text Score: {text_score:.3f}")

                    lookup_key = str(fig_num).strip()
                    img_path = saved_figures_map.get(lookup_key)
                    
                    pbar.write(f"----------> image path: {img_path}")

                    if img_path and os.path.exists(img_path):
                        # Ask the Vision Model
                        vision_res = vision_brain.analyze_circuit(img_path, caption)
                        visual_score = vision_res['visual_score']
                        hybrid_score = (text_score * 0.6) + (visual_score * 0.4)
                        pbar.write(f"       -> Vision Analysis: {vision_res['analysis'][:50]}... (Score: {visual_score})")
                        pbar.write(f"       -> Hybrid Score: {hybrid_score:.3f}")
                        if hybrid_score > 0.35:
                            is_kept = True
                            # Save the rich description!
                            item['vision_description'] = vision_res['analysis']
                            pbar.write(f"   [Found] Fig{fig_num} | Hybrid: {hybrid_score:.2f} | {vision_res['analysis'][:40]}...")
                    
                    else:
                        # Fallback: If image missing, rely strictly on text
                        if text_score > 0.45:
                            is_kept = True
                            pbar.write(f"       -> [Kept-TextOnly] High conf ({text_score:.3f}) missing image.")
                    
                    if is_kept and img_path:

                        filename = os.path.basename(img_path)
                        final_img_path = os.path.join(FINAL_IMAGES_DIR, filename)
                        
                        shutil.copy2(img_path, final_img_path)
                        
                        dataset_entry = {
                            "arxiv_number": str(item.get('arxiv_number', paper_id)),
                            "page_number": int(item.get('page_number', 0)),
                            "figure_number": int(item.get('figure_number', 0)),
                            "quantum_gates": item.get('quantum_gates', []), 
                            "quantum_problem": item.get('quantum_problem', "Unknown"),
                            "descriptions": item.get('descriptions', []),
                            "text_positions": item.get('text_positions', []),
                            # Extra AI Metadata (Optional but good for report)
                            "caption_text": caption,
                            "ai_vision_analysis": item.get('vision_description', "")
                        }
                        
                        global_dataset[filename] = dataset_entry

                        valid_circuit_count += 1
                        
                        tag = f"Pg{item.get('page_number','?')}_Fig{fig_num}"
                        location_tags.append(tag)

                        pbar.write(f"   [Saved] {filename}")

                valid_circuit_count = len(final_metadata)
                
                
                # E. Save JSON Dataset
                if valid_circuit_count > 0:
                    save_dataset(global_dataset)
                
                parser.close()
                
            except Exception as e:
                pbar.write(f"[Error] {paper_id}: {e}")
                location_tags.append("Error")

            # F. Log to CSV
            locations_str = "; ".join(location_tags)
            update_csv_log(CSV_OUTPUT_FILE, paper_id, valid_circuit_count, locations_str)
            total_circuits_collected = len(global_dataset)
            
            # G. Stop Condition
            if total_circuits_collected >= 250:
                pbar.write("[Success] Reached 250 images. Stopping early.")
                break

            # H. Sleep (Politeness)
            sleep_time = random.uniform(3, 4)
            pbar.set_postfix({"Found": total_circuits_collected, "Last": f"{sleep_time:.1f}s"})
            time.sleep(sleep_time)
            pbar.update(1)

if __name__ == "__main__":
    main()