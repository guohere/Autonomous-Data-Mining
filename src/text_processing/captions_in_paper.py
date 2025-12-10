import os
import sys

# Get the directory of the current script (src/text_processing)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory (src)
parent_dir = os.path.dirname(current_dir)

# Add the parent directory to sys.path so Python can find 'utils.py'
sys.path.append(parent_dir)

from utils import QuantumPaperParser, download_arxiv_paper, load_arxiv_papers

# ==========================================
# CONFIGURATION
# ==========================================
ARXIV_PAPERS = load_arxiv_papers("paper_list_63.txt") 
    
    # Or use manual list for testing:
    # :20  21:40 41:60
ARXIV_PAPERS = ARXIV_PAPERS[0:1]

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    
    for paper_id in ARXIV_PAPERS:
        print(f"\n--- Processing {paper_id} ---")

        # 1. Download
        pdf_path = download_arxiv_paper(paper_id)

        if pdf_path:
            parser = QuantumPaperParser(pdf_path)

            # --- Task A: Get list of captions ---
            captions = parser.extract_captions_list()
            
            print(f"Found {len(captions)} captions.")

            # --- Task B: Get text only (saved to file) ---
            clean_text = parser.extract_clean_text()
            text_file_path = os.path.join(parser.output_folder, "paper_text.txt")
            with open(text_file_path, "w", encoding="utf-8") as f:
                f.write("=== CAPTIONS EXTRACTED ===\n\n")
                
                # 2. Loop through the list and format each item as a string
                for cap in captions:
                    # Formats as: [Page 3] Figure 1: The diagram of...
                    line = f"[Page {cap['page']}] {cap['text']}\n" 
                    f.write(line)
                
                # 3. Add a separator and then the main text
                f.write("\n=== MAIN TEXT BODY ===\n\n")
                f.write(clean_text)
                
            print(f"Clean text saved to: {text_file_path}")

            # --- Task C: Extract Figures (Images) ---
            # Uncomment the line below if you want to extract images too
            # images = parser.extract_figures()
            # print(f"Extracted {len(images)} images.")

            parser.close()
        
        else:
            print("Skipping due to download error.")