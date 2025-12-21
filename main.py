# -*- coding: utf-8 -*-
"""
Main entry point for the Quantum Circuit Dataset extraction pipeline.
Project Work Natural Language Processing - Winter 2025
"""

import os
import requests
import torch
import gc
from tqdm import tqdm
from PIL import Image 
import cv2

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor
from src.data_handler import DataHandler

# --- CONFIGURATION ---
VISION_THRESHOLD = 0.5 

def main():
    """
    Main execution pipeline for the Quantum Circuit Dataset extraction.

    Iterates through the paper list, downloads PDFs, extracts figures,
    analyzes them using Vision Agents, and saves valid quantum circuits
    to a JSONL dataset.

    Returns
    -------
    None
    """
    print(f"--- Starting Pipeline: Goal {config.TARGET_IMAGES} Images ---")

    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"[Error] Paper list not found at {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # Initialize Agents
    data_handler = DataHandler()
    extractor = FigureExtractor()
    vision = VisionAgent()
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    processed_papers = set()
    
    # Check if we are resuming
    total_extracted = len(data_handler.get_accepted_filenames())
    if total_extracted > 0:
        print(f"   [Resume] Found {total_extracted} existing images in dataset.")

    try:
        pbar = tqdm(paper_list, desc="Processing Papers")
        
        for paper_id in pbar:
            if total_extracted >= config.TARGET_IMAGES:
                pbar.write(f"\n[GOAL REACHED] Collected {total_extracted} images.")
                break

            processed_papers.add(paper_id)
            
            # A. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                data_handler.log_paper_count(paper_id, 0)
                continue

            # B. Process PDF
            pdf_proc = PDFProcessor(pdf_path)
            valid_count_this_paper = 0
            
            try:
                full_text = pdf_proc.get_full_text()
                # Note: We don't pass output_folder anymore, or we just ignore it in extractor
                figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR) 

                if not figures:
                    data_handler.log_paper_count(paper_id, 0)
                    continue

                # C. Vision Analysis
                for fig in figures:
                    if total_extracted >= config.TARGET_IMAGES: break
                    
                    # 1. Convert Memory Image (OpenCV BGR) -> PIL (RGB)
                    img_rgb = cv2.cvtColor(fig['image_np'], cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(img_rgb)

                    # 2. Check Validity (Pass PIL object, not path)
                    score, details = vision.get_classification_score(pil_image, fig['caption'])
                    
                    if score > VISION_THRESHOLD:
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        cap_start, cap_end = miner.find_caption_position(full_text, fig['caption'])
                        context_str = " ".join(descriptions)
                        
                        # 3. Extract Details (Pass PIL object)
                        details = vision.extract_details(pil_image, fig['caption'], context_str)
                        final_positions = [(cap_start, cap_end)] + positions

                        if details.get("is_circuit"):
                            # --- VALIDATION PASSED: SAVE NOW ---
                            entry_key = fig['proposed_filename']
                            save_path = os.path.join(config.FINAL_IMAGE_DIR, entry_key)
                            
                            # Save to disk
                            cv2.imwrite(save_path, fig['image_np'])
                            
                            entry_data = {
                                "arxiv_number": paper_id,
                                "page_number": int(fig['page']),
                                "figure_number": fig['figure_number'],
                                "quantum_gates": data_handler.clean_gates(details.get('gates', [])),
                                "quantum_problem": details.get('quantum_problem', 'Unknown'),
                                "descriptions": [fig['caption']] + descriptions,
                                "text_position": final_positions
                            }
                            
                            if data_handler.save_entry(entry_key, entry_data):
                                valid_count_this_paper += 1
                                total_extracted += 1
                                pbar.write(f"   [+] ADDED: {entry_key}")

                    torch.cuda.empty_cache()

                data_handler.log_paper_count(paper_id, valid_count_this_paper)

            except Exception as e:
                pbar.write(f"[Error Processing {paper_id}] {e}")
                data_handler.log_paper_count(paper_id, 0)
            
            finally:
                pdf_proc.close()
                gc.collect()

    except KeyboardInterrupt:
        print("\n[!] Stopped by user.")
    
    finally:
        # --- FINALIZATION & CLEANUP ---
        data_handler.log_remaining_papers(paper_list, processed_papers)
        data_handler.finalize_dataset()
        data_handler.cleanup_orphaned_images() # <--- Clean and simple!
        
        session.close()

if __name__ == "__main__":
    main()