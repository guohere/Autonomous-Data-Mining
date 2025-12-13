import os
import time
import random  # Import random for jitter
import requests
import config

# Keep your contact info, this is good practice
USER_AGENT = "StudentProject_Exam63/1.0 (mailto:x.guo@oth-aw.de)"

def download_paper(paper_id, session=None):
    """
    Downloads a paper from the ArXiv Export Mirror.
    """
    clean_id = paper_id.replace("arXiv:", "").strip()
    save_path = os.path.join(config.PDF_CACHE_DIR, f"{clean_id}.pdf")
    
    # --- 1. Smart Local Check ---
    if os.path.exists(save_path):
        if os.path.getsize(save_path) > 10000:
            return save_path
        else:
            try:
                os.remove(save_path)
            except OSError:
                pass

    # --- 2. Setup Session ---
    should_close = False
    if session is None:
        session = requests.Session()
        # Add a Referer to look more legitimate
        session.headers.update({
            "User-Agent": USER_AGENT,
            "Referer": f"https://arxiv.org/abs/{clean_id}" 
        })
        should_close = True

    # !!! CRITICAL FIX: Use export.arxiv.org !!!
    url = f"https://export.arxiv.org/pdf/{clean_id}.pdf"

    try:
        # --- 3. Randomized Delay (Jitter) ---
        # Sleep 3 to 8 seconds. Randomness prevents pattern detection.
        sleep_time = random.uniform(10, 15) 
        time.sleep(sleep_time)
        
        resp = session.get(url, timeout=30)
        
        if resp.status_code == 200 and 'application/pdf' in resp.headers.get('Content-Type', ''):
            with open(save_path, "wb") as f:
                f.write(resp.content)
            return save_path
            
        elif resp.status_code == 403:
            print(f"[BLOCKED] 403 Forbidden for {clean_id}.")
            # If blocked, wait longer before the next try (Backoff)
            time.sleep(60) 
            return None
        
        else:
            print(f"[Error] Status {resp.status_code} for {clean_id}")
            return None
            
    except Exception as e:
        print(f"[Download Error] {paper_id}: {e}")
        return None
        
    finally:
        if should_close:
            session.close()
            
    return None