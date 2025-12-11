import os
import re
import requests
from requests.adapters import HTTPAdapter, Retry

def download_arxiv_pdf(identifier: str,
                      out_dir: str = ".",
                      filename: str | None = None,
                      timeout: int = 30,
                      max_retries: int = 3) -> str:
    """
    Download an arXiv paper PDF given an identifier like:
      - "arXiv:2509.00912"
      - "2509.00912v2"
      - "2509.00912"
      - "hep-th/9901001"
    
    Returns the path to the saved file on success.
    Raises ValueError on invalid identifier, requests.HTTPError on bad HTTP responses.
    """
    identifier = identifier.strip()
    # remove optional "arXiv:" prefix
    if identifier.lower().startswith("arxiv:"):
        identifier = identifier.split(":", 1)[1].strip()

    # Basic validation for modern style IDs: YYYY.NNNNN or YYYY.NNNN with optional vN
    modern_re = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$", re.IGNORECASE)
    # Old style: category/NNNNNNN with optional vN (e.g., hep-th/9901001)
    old_re = re.compile(r"^[a-zA-Z\-]+(/\d{7})(v\d+)?$", re.IGNORECASE)

    if not (modern_re.match(identifier) or old_re.match(identifier)):
        # allow a little leniency: if it contains '/', assume old style; else attempt modern
        if "/" not in identifier and not modern_re.match(identifier):
            raise ValueError(f"Unrecognized arXiv identifier format: '{identifier}'")
        # else proceed (we accept it)

    # Construct PDF URL
    pdf_url = f"https://arxiv.org/pdf/{identifier}.pdf"

    # Prepare output directory
    os.makedirs(out_dir, exist_ok=True)
    if filename is None:
        # Default filename: <id>.pdf (replace slashes for old-style IDs)
        safe_id = identifier.replace("/", "_")
        filename = f"{safe_id}.pdf"
    out_path = os.path.join(out_dir, filename)

    # Configure requests session with retries
    session = requests.Session()
    retries = Retry(
        total=max_retries,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"])
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    with session.get(pdf_url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()  # raise for HTTP errors

        # Basic content-type check (arXiv serves PDFs with content-type that usually contains 'pdf')
        ct = resp.headers.get("Content-Type", "")
        if "pdf" not in ct.lower() and resp.status_code == 200:
            # It's possible the request redirected to an HTML page; warn but still try to save if bytes look like PDF
            # We'll peek at the first bytes to see if it's PDF magic bytes.
            peek = resp.raw.read(4)
            resp.raw.seek(0)
            if peek != b"%PDF":
                raise requests.HTTPError(f"Expected PDF content but got Content-Type: {ct}")

        total = resp.headers.get("Content-Length")
        if total is not None:
            total = int(total)

        # Stream to file with a simple progress indicator
        chunk_size = 8192
        downloaded = 0
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\rDownloading {filename}: {downloaded}/{total} bytes ({pct:5.1f}%)", end="")
            # final newline after progress
            if total:
                print()

    return out_path


# Example usage:
if __name__ == "__main__":
    # Example identifiers:
    # "arXiv:2509.00912", "2509.00912v2", "hep-th/9901001"
    id_input = "arXiv:2509.00912"
    try:
        saved = download_arxiv_pdf(id_input, out_dir="downloads")
        print(f"Saved PDF to: {saved}")
    except Exception as e:
        print("Download failed:", e)
