import os
import time
import random 
import requests
import config

USER_AGENT = "StudentProject_Exam63/1.0 (mailto:x.guo@oth-aw.de)"

def download_paper(paper_id, session=None):
    """
    Downloads a paper from Arxiv with strict rate limiting to avoid bans.
    Returns: Local file path if successful, None otherwise.
    """
    clean_id = paper_id.replace("arXiv:", "").strip()
    
    save_path = os.path.join(config.PDF_CACHE_DIR, f"{clean_id}.pdf")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if os.path.exists(save_path):
        if os.path.getsize(save_path) > 10000: # 10KB minimum
            return save_path
        else:
            print(f"[Downloader] Found empty/corrupt file for {clean_id}. Deleting...")
            try:
                os.remove(save_path)
            except OSError:
                pass
    # --- 2. Setup Session ---
    should_close = False
    if session is None:
        session = requests.Session()
        should_close = True

    # Polite Headers
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Referer": f"https://arxiv.org/abs/{clean_id}" # Looks like you came from the abstract page
    })

    # Use export.arxiv.org (Dedicated mirror for bots/scrapers)
    url = f"https://export.arxiv.org/pdf/{clean_id}.pdf"

    try:
        sleep_time = random.uniform(15, 25)
        time.sleep(sleep_time)
        resp = session.get(url, timeout=45) # Increased timeout for slow mirrors
        if resp.status_code == 200 and 'application/pdf' in resp.headers.get('Content-Type', ''):
            with open(save_path, "wb") as f:
                f.write(resp.content)
            print(f"[Downloader] Saved {clean_id}")
            return save_path
            
        elif resp.status_code == 403 or resp.status_code == 429:
            # 403 = Forbidden, 429 = Too Many Requests
            print(f"[BLOCKED] Server blocked {clean_id} (Status {resp.status_code}).")
            time.sleep(300) # 5 Minute Penalty Box
            return None
        else:
            print(f"[Downloader] Failed {clean_id} (Status {resp.status_code})")
            return None
            
    except Exception as e:
        print(f"[Download Error] {paper_id}: {e}")
        return None
        
    finally:
        if should_close:
            session.close()