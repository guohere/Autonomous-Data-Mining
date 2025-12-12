import os
import time
import requests
import config

# !!! REQUIRED: Replace with your actual student email !!!
# arXiv specifically asks for contact info in the User-Agent so they can contact you if a script breaks something.
USER_AGENT = "StudentProject_Exam63/1.0 (mailto:x.guo@oth-aw.de)"

def download_paper(paper_id, session=None):
    """
    Downloads a paper from arXiv using a persistent session to avoid bans.
    """
    clean_id = paper_id.replace("arXiv:", "").strip()
    save_path = os.path.join(config.PDF_CACHE_DIR, f"{clean_id}.pdf")
    
    # --- 1. Smart Local Check (No Internet Needed) ---
    if os.path.exists(save_path):
        # Check if file is valid (>10KB)
        if os.path.getsize(save_path) > 10000:
            return save_path
        else:
            try:
                os.remove(save_path) # Delete corrupt file
            except OSError:
                pass

    # --- 2. Setup Session ---
    # If main.py didn't pass a session, create a temporary one (slower, but works)
    should_close = False
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        should_close = True

    url = f"https://arxiv.org/pdf/{clean_id}.pdf"

    try:
        # --- 3. Polite Delay ---
        # Sleep ONLY if we are actually hitting the server
        time.sleep(15) 
        
        resp = session.get(url, timeout=30)
        
        if resp.status_code == 200 and 'application/pdf' in resp.headers.get('Content-Type', ''):
            with open(save_path, "wb") as f:
                f.write(resp.content)
            return save_path
            
        elif resp.status_code == 403:
            print(f"[BLOCKED] 403 Forbidden for {clean_id}. You might be temporarily banned.")
            return None
            
    except Exception as e:
        print(f"[Download Error] {paper_id}: {e}")
        return None
        
    finally:
        if should_close:
            session.close()
            
    return None