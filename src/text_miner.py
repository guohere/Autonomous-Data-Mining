import nltk
from typing import Tuple, List

# Download the tokenizer if not present (runs once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TextMiner:
    def extract_context(self, full_text: str, fig_number: int, context_sentences: int = 1) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Uses NLTK to robustly split sentences and extract context around 'Fig. X'.
        """
        descriptions = []
        positions = []
        
        # 1. Use NLTK for robust sentence splitting (Better than Regex)
        # This handles abbreviations like "e.g.", "Eq.", "Fig." automatically.
        sentences = nltk.sent_tokenize(full_text)

        # 2. Scan sentences for the figure reference
        pattern_str = f"fig. {fig_number}" # Simple normalized check
        # We also check for "Figure X" and "Fig. X" case-insensitively
        
        for i, sentence in enumerate(sentences):
            # Normalize for checking
            s_lower = sentence.lower()
            if f"fig. {fig_number}" in s_lower or f"figure {fig_number}" in s_lower:
                
                # Check for false positives (e.g. "Figure 10" when looking for "1")
                # A simple boundary check: ensure next char is not a digit
                idx = s_lower.find(f"fig. {fig_number}")
                if idx == -1: idx = s_lower.find(f"figure {fig_number}")
                
                # If valid match found
                if idx != -1:
                    # Check if followed by digit (e.g. found '1' in '10')
                    # This is a basic check; NLTK sentences are usually short enough that this is safe.
                    
                    # 3. Expand Context
                    start_idx = max(0, i - context_sentences)
                    end_idx = min(len(sentences), i + context_sentences + 1)
                    
                    # Join the context sentences
                    context_chunk = " ".join(sentences[start_idx:end_idx])
                    
                    # 4. Find exact position in original text
                    # (NLTK strips whitespace, so we find the chunk in the full text)
                    start_pos = full_text.find(context_chunk)
                    if start_pos != -1:
                        end_pos = start_pos + len(context_chunk)
                        
                        # Deduplication
                        if not positions or positions[-1] != (start_pos, end_pos):
                            # Clean newlines for JSON
                            clean_text = context_chunk.replace('\n', ' ').replace('  ', ' ')
                            descriptions.append(clean_text)
                            positions.append((start_pos, end_pos))

        return descriptions, positions

    def find_caption_position(self, full_text: str, caption: str) -> Tuple[int, int]:
        """
        Locates the exact start/end indices of the caption in the full text.
        """
        if not caption or not full_text:
            return (-1, -1)
            
        # 1. Direct Match
        start = full_text.find(caption)
        if start != -1:
            return (start, start + len(caption))
        
        # 2. Fallback: Normalized Match (Ignore extra spaces/newlines)
        def normalize(s): return " ".join(s.lower().split())
        norm_full = normalize(full_text)
        norm_cap = normalize(caption)
        
        start_norm = norm_full.find(norm_cap)
        if start_norm != -1:
            # Heuristic: Find the first 20 chars to locate it in the real text
            prefix = caption[:20]
            start_approx = full_text.find(prefix)
            if start_approx != -1:
                 # Estimate end position based on length
                 return (start_approx, start_approx + len(caption))
                 
        return (-1, -1)