import os
import requests

def download_arxiv_pdf(arxiv_name: str, out_dir: str = ".") -> str:
    """
    Download an arXiv PDF given an identifier like 'arXiv:2509.00912'
    or '2509.00912' and save it as '<id>.pdf' in out_dir.
    Returns the output file path.
    """
    # Normalize ID (strip optional 'arXiv:' prefix and whitespace)
    arxiv_id = arxiv_name.strip()
    if arxiv_id.lower().startswith("arxiv:"):
        arxiv_id = arxiv_id.split(":", 1)[1].strip()

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{arxiv_id}.pdf")

    # Stream download to avoid loading entire file into memory
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    return out_path

path = download_arxiv_pdf("arXiv:2509.00912", out_dir="papers")
print("Saved to:", path)
