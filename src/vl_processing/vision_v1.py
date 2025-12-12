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
START_INDEX = 90
END_INDEX = 120  

def update_csv_log(csv_path, paper_id, count, locations=""):
    """Appends the result to the CSV file with 3 columns."""
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Arxiv ID", "Extracted Images", "Circuit Locations (Score)"])
        writer.writerow([paper_id, count, locations])

def load_or_create_dataset():
    if os.path.exists(FINAL_DATASET_FILE):
        try:
            with open(FINAL_DATASET_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_dataset(dataset):
    with open(FINAL_DATASET_FILE, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4)

def main():

    if not os.path.exists(FINAL_IMAGES_DIR):
        os.makedirs(FINAL_IMAGES_DIR)
        print(f"[System] Created final image folder: {FINAL_IMAGES_DIR}")

    print("[System] Initializing AI Engines...")
    kb_engine = QuantumKnowledgeBase()
    judge = CircuitJudge(threshold=0.25)
    vision_brain = VisionAgent()

    if not os.path.exists(PAPER_LIST_FILE):
        print(f"[Error] File not found: {PAPER_LIST_FILE}")
        return

    all_papers = load_arxiv_papers(PAPER_LIST_FILE)
    if not all_papers:
        print("No papers found.")
        return

    target_papers = all_papers[START_INDEX:END_INDEX] if END_INDEX else all_papers[START_INDEX:]
    print(f"[System] Processing {len(target_papers)} papers...\n")

    global_dataset = load_or_create_dataset()
    total_circuits_collected = len(global_dataset)
    
    with tqdm(total=len(target_papers), desc="Processing", unit="paper") as pbar:
        
        for paper_id in target_papers:
            pdf_path = download_arxiv_paper(paper_id)
            
            if not pdf_path:
                update_csv_log(CSV_OUTPUT_FILE, paper_id, 0, "Download Failed")
                pbar.update(1) 
                continue

            valid_circuit_count = 0
            location_tags = [] 
            
            try:
                parser = QuantumPaperParser(pdf_path, paper_id, kb_engine)
                raw_metadata, clean_text = parser.extract_metadata()
                saved_figures_map = parser.extract_figures() 
                
                if len(clean_text) < 500:
                    pbar.write(f"[CRITICAL] {paper_id}: Text too short.")

                for item in raw_metadata:
                    caption = item.get('caption_text', '').strip()
                    fig_num = item.get('figure_number')

                    if len(caption) < 10: 
                        continue
                    
                    # 1. Text Analysis
                    caption_emb = judge.model.encode(caption, convert_to_tensor=True)
                    text_score = util.cos_sim(judge.anchor_embedding, caption_emb).item()
                    
                    lookup_key = str(fig_num).strip()
                    img_path = saved_figures_map.get(lookup_key)

                    is_kept = False
                    hybrid_score = text_score 
                    
                    # 2. Vision Analysis (Only if image exists)
                    if img_path and os.path.exists(img_path):
                        # Optimization: Only run expensive vision if text score is vaguely promising (>0.10)
                        if text_score > 0.10: 
                            vision_res = vision_brain.analyze_circuit(img_path, caption)
                            visual_score = vision_res['visual_score']
                            hybrid_score = (text_score * 0.6) + (visual_score * 0.4)
                            
                            if hybrid_score > 0.35:
                                is_kept = True
                                item['vision_description'] = vision_res['analysis']
                        else:
                            # Text score too low, skip vision to save time/tokens
                            hybrid_score = text_score 
                    else:
                        # Fallback: Text only
                        if text_score > 0.45:
                            is_kept = True
                    
                    # --- 3. LOGGING (Record Score for CSV) ---
                    # We format it like: Pg1_Fig2(0.88) or Pg1_Fig2(REJECT:0.12)
                    status_str = "" if is_kept else "REJECT:"
                    tag = f"Pg{item.get('page_number','?')}_Fig{fig_num}({status_str}{hybrid_score:.2f})"
                    location_tags.append(tag)

                    # --- 4. SAVING ---
                    if is_kept:
                        # Prepare image path
                        final_filename = f"{paper_id}_Fig{fig_num}.png" # Better naming
                        if img_path:
                            final_filename = os.path.basename(img_path)
                            final_img_path = os.path.join(FINAL_IMAGES_DIR, final_filename)
                            shutil.copy2(img_path, final_img_path)

                        dataset_entry = {
                            "arxiv_number": str(item.get('arxiv_number', paper_id)),
                            "page_number": int(item.get('page_number', 0)),
                            "figure_number": int(item.get('figure_number', 0)),
                            "caption_text": caption,
                            "ai_score": hybrid_score,
                            "ai_vision_analysis": item.get('vision_description', "")
                        }
                        
                        global_dataset[final_filename] = dataset_entry
                        valid_circuit_count += 1
                        pbar.write(f"   [Saved] {final_filename} (Score: {hybrid_score:.2f})")

                parser.close()
                
            except Exception as e:
                pbar.write(f"[Error] {paper_id}: {e}")
                location_tags.append(f"Error: {str(e)[:20]}")

            # Save incrementally if we found something new
            if valid_circuit_count > 0:
                save_dataset(global_dataset)

            # Log to CSV (Now includes scores in the tags!)
            locations_str = "; ".join(location_tags)
            update_csv_log(CSV_OUTPUT_FILE, paper_id, valid_circuit_count, locations_str)
            
            total_circuits_collected = len(global_dataset)
            if total_circuits_collected >= 250:
                pbar.write("[Success] Reached 250 images. Stopping early.")
                break

            pbar.update(1)

    # --- FINAL SAFETY SAVE ---
    print(f"[System] Loop finished. Saving global dataset with {len(global_dataset)} entries.")
    save_dataset(global_dataset)

if __name__ == "__main__":
    main()