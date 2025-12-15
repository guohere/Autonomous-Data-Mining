import fitz  # PyMuPDF
import re

class CaptionMatcher:
    def __init__(self, pdf_path):
        self.doc = fitz.open(pdf_path)
        # Regex to find "Fig. 1", "Figure 2", "FIG 3", etc.
        self.fig_pattern = re.compile(r"(?:Fig\.?|Figure|FIG)\s*(\d+)", re.IGNORECASE)

    def get_figures_on_page(self, page_num):
        """
        Returns a sorted list of figure numbers found on the page text.
        Format: [{'number': '1', 'y': 150.5}, {'number': '2', 'y': 500.0}]
        """
        if page_num >= len(self.doc):
            return []

        page = self.doc[page_num]
        text_blocks = page.get_text("blocks") # (x0, y0, x1, y1, "text", ...)
        
        found_figs = []
        
        for block in text_blocks:
            text = block[4]
            # Search for pattern in this block
            matches = self.fig_pattern.findall(text)
            if matches:
                # Use the Y1 coordinate (bottom of text) to sort vertically
                y_coord = block[3] 
                for match in matches:
                    found_figs.append({
                        'number': match,
                        'y': y_coord,
                        'full_caption': text.strip().replace('\n', ' ')[:100] # Store snippet for debug
                    })
        
        # Sort by vertical position (Top to Bottom)
        # This aligns with how YOLO usually detects (and how we read)
        found_figs.sort(key=lambda x: x['y'])
        return found_figs

    def close(self):
        self.doc.close()