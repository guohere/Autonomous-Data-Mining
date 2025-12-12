import os
import time
import random
import requests
from tqdm import tqdm
import config  # Ensure config.py is accessible

# --- CONFIGURATION ---
USER_AGENT = "StudentProject_Exam63/1.0 (mailto:x.guo@oth-aw.de)"
DOWNLOAD_LIMIT = 400  # Only download this many to be safe
MIN_WAIT = 30         # Seconds
MAX_WAIT = 60         # Seconds

def background_download():
    print("--- 🐢 Starting Slow Background Downloader ---")
    
    # 1. Setup
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Missing list: {config.PAPER_LIST_PATH}")
        return

    os.makedirs(config.PDF_CACHE_DIR, exist_ok=True)

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    downloaded_count = 0
    
    # 2. Iterate
    for paper_id in tqdm(paper_list, desc="Downloading (Slowly)"):
        
        if downloaded_count >= DOWNLOAD_LIMIT:
            print(f"Reached limit of {DOWNLOAD_LIMIT} papers. Stopping.")
            break

        # Clean ID
        clean_id = paper_id.replace("arXiv:", "").replace("/", "_").strip()
        save_path = os.path.join(config.PDF_CACHE_DIR, f"{clean_id}.pdf")

        # Skip if exists (Offline Mode)
        if os.path.exists(save_path) and os.path.getsize(save_path) > 10000:
            continue 

        # Download
        url = f"https://arxiv.org/pdf/{clean_id}.pdf"
        try:
            # Sleep BEFORE request to be safe
            sleep_time = random.randint(MIN_WAIT, MAX_WAIT)
            time.sleep(sleep_time)
            
            resp = session.get(url, timeout=30)
            
            # Check for CAPTCHA/Block
            if 'text/html' in resp.headers.get('Content-Type', '') or resp.status_code == 403:
                print(f"\n⛔ BLOCKED on {paper_id}. Stopping script to protect IP.")
                break
            
            if resp.status_code == 200:
                with open(save_path, "wb") as f:
                    f.write(resp.content)
                downloaded_count += 1
                # Optional: Print progress to know it's alive
                # print(f"  + Downloaded {clean_id}")
            else:
                print(f"  [!] Failed {paper_id}: Status {resp.status_code}")

        except Exception as e:
            print(f"  [!] Error {paper_id}: {e}")

    print("Background downloader finished.")

if __name__ == "__main__":
    background_download()