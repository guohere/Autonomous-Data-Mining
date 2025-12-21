import os
import time
import random 
import requests
import config

# Identifying yourself helps avoid auto-bans.
# Arxiv admins can see this in their logs and know you are a student, not a botnet.
USER_AGENT = "StudentProject_Exam63/1.0 (mailto:x.guo@oth-aw.de)"

def download_paper(paper_id, session=None):
    """
    Downloads a PDF paper from Arxiv with strict rate limiting mechanisms.

    This function implements a mandatory delay (15-25s) and a penalty box (300s) 
    for 403/429 errors to comply with Arxiv's API usage policy.

    Parameters
    ----------
    paper_id : str
        The Arxiv ID (e.g., "arXiv:2305.10293" or "2305.10293").
    session : requests.Session, optional
        An active requests Session object. If None, a new session is created.

    Returns
    -------
    str or None
        The local file path to the downloaded PDF if successful, otherwise None.
    """
    # Clean ID (remove version v1/v2 if you want the latest, or keep it)
    # usually "2305.10293" works best for the export mirror
    clean_id = paper_id.replace("arXiv:", "").strip()
    
    # Use the cache directory from your config
    save_path = os.path.join(config.PDF_CACHE_DIR, f"{clean_id}.pdf")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # --- 1. Smart Local Check (Instant) ---
    if os.path.exists(save_path):
        # Check if file is valid (not empty/corrupted)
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
        # --- 3. Strict Safety Delay ---
        # "15 seconds and more" -> Random between 15s and 25s
        sleep_time = random.uniform(15, 25)
        
        # Optional: Print verify (can remove later)
        # print(f"[Downloader] Waiting {sleep_time:.1f}s before fetching {clean_id}...") 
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
            print("!!! PAUSING FOR 5 MINUTES TO COOL DOWN !!!")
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