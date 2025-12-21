import nltk
import re
from typing import Tuple, List

# Download the tokenizer if not present (runs once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TextMiner:
    def extract_context(self, full_text: str, fig_number: int, context_sentences: int = 1) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Splits the text into sentences and extracts the sentences surrounding a specific Figure reference.

        Parameters
        ----------
        full_text : str
            The complete text extracted from the PDF.
        fig_number : int
            The number of the figure to look for (e.g., 1 for "Fig. 1").
        context_sentences : int, optional
            The number of sentences before and after the match to include (default is 1).

        Returns
        -------
        Tuple[List[str], List[Tuple[int, int]]]
            - A list of context strings (descriptions).
            - A list of tuples containing (start_index, end_index) of the text in full_text.
        """
        descriptions = []
        positions = []
        
        sentences = nltk.sent_tokenize(full_text)

        # Regex: Matches "Fig X" or "Figure X" only if NOT followed immediately by a digit
        regex_pattern = re.compile(rf"(?:fig\.?|figure)\s+{fig_number}(?![0-9])", re.IGNORECASE)

        for i, sentence in enumerate(sentences):
            if regex_pattern.search(sentence):
                # Expand Context
                start_idx = max(0, i - context_sentences)
                end_idx = min(len(sentences), i + context_sentences + 1)
                
                context_chunk = " ".join(sentences[start_idx:end_idx])
                
                # Find exact position in original text
                start_pos = full_text.find(context_chunk)
                if start_pos != -1:
                    end_pos = start_pos + len(context_chunk)
                    
                    if not positions or positions[-1] != (start_pos, end_pos):
                        clean_text = context_chunk.replace('\n', ' ').replace('  ', ' ')
                        descriptions.append(clean_text)
                        positions.append((start_pos, end_pos))

        return descriptions, positions

    def find_caption_position(self, full_text: str, caption: str) -> Tuple[int, int]:
        """
        Locates the start and end indices of a specific caption within the full text.
        
        This method employs a multi-stage fallback strategy to handle formatting differences 
        (e.g., newlines in PDF text vs. spaces in extracted captions).

        Parameters
        ----------
        full_text : str
            The complete text of the document.
        caption : str
            The caption text to locate.

        Returns
        -------
        Tuple[int, int]
            A tuple (start_index, end_index). Returns (-1, -1) if not found.
        """
        if not caption or not full_text:
            return (-1, -1)

        # 1. Try Exact Match first (Fastest)
        start = full_text.find(caption)
        if start != -1:
            return (start, start + len(caption))

        # 2. Try Flexible Regex Match (Robust)
        #    Split caption into words and create a regex that allows any whitespace (\s+) between them.
        #    e.g. "Figure 1" matches "Figure\n1" in the text.
        
        # Split clean words
        words = caption.split()
        if not words: 
            return (-1, -1)

        # Escape special chars (like '(', '+', '.') in words so regex doesn't crash
        escaped_words = [re.escape(w) for w in words]
        
        # Join with \s+ (matches space, tab, newline)
        # We truncate super long captions to first 50 words for performance if needed, 
        # but usually full match is preferred. 
        pattern_str = r"\s+".join(escaped_words)
        
        try:
            match = re.search(pattern_str, full_text)
            if match:
                return match.span() # Returns (start, end) tuple
        except Exception:
            # Fallback if regex fails (e.g. caption too massive)
            pass

        # 3. Last Resort: Match just the Header (first 10 words)
        #    If the tail of the caption is messy, at least find the start.
        if len(words) > 5:
            header_part = words[:10]
            header_pattern = r"\s+".join([re.escape(w) for w in header_part])
            match_header = re.search(header_pattern, full_text)
            if match_header:
                # Estimate end position based on caption length
                return (match_header.start(), match_header.start() + len(caption))

        return (-1, -1)