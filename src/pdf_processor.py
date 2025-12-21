import fitz  # PyMuPDF
import re

class PDFProcessor:
    def __init__(self, pdf_path):
        """
        Parameters
        ----------
        pdf_path : str
            Path to the PDF file.
        """
        self.pdf_path = pdf_path
        self.doc = fitz.open(pdf_path)

    def get_full_text(self):
        """
        Concatenates text from all pages in the PDF.

        Returns
        -------
        str
            Full string content of the PDF.
        """
        
        full_text = ""
        for page in self.doc:
            full_text += page.get_text() + "\n"
        return full_text

    def extract_captions_on_page(self, page_index):
        """
        Scans a specific page for text blocks starting with 'Fig.' or 'Figure'.

        Parameters
        ----------
        page_index : int
            The 0-based index of the page.

        Returns
        -------
        List[Dict[str, Any]]
            A list of dictionaries, where each dict contains:
            - 'number': int (The figure number)
            - 'bbox': fitz.Rect (The bounding box of the text block)
            - 'text': str (The full caption text)
        """
        try:
            page = self.doc[page_index]
            text_blocks = page.get_text("dict")["blocks"]
            captions = []

            # Regex for "Fig 1", "Figure 1", "Fig. 1"
            # It captures the number in group(1)
            pattern = re.compile(r"^(?:Fig(?:ure)?\.?)\s*(\d+)", re.IGNORECASE)

            for block in text_blocks:
                if "lines" not in block: continue
                for line in block["lines"]:
                    # We check the first span of the line for the "Fig X" starter
                    if not line["spans"]: continue
                    
                    first_span = line["spans"][0]
                    text = first_span["text"].strip()
                    
                    match = pattern.search(text)
                    if match:
                        fig_num = int(match.group(1))
                        
                        # Reconstruct full caption text from all spans in this block
                        full_caption = " ".join([s["text"] for line in block["lines"] for s in line["spans"]])
                        
                        captions.append({
                            'number': fig_num,
                            'bbox': fitz.Rect(block["bbox"]), # Use block bbox for robust matching
                            'text': full_caption
                        })
            return captions
        except Exception as e:
            print(f"[PDF Warning] Caption scan failed on p{page_index}: {e}")
            return []

    def close(self):
        self.doc.close()