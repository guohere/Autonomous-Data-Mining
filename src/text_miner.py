import nltk
import re  # <--- [IMPORTANT] You must import 're'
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
        
        # 1. Use NLTK for robust sentence splitting
        sentences = nltk.sent_tokenize(full_text)

        # --- [FIX START] --- 
        # We construct a Regex Pattern with "Negative Lookahead" (?![0-9])
        # Meaning: Match "Fig X" ONLY if the character immediately after X is NOT a digit.
        #
        # Breakdown:
        # (?:fig\.?|figure) -> Matches "fig", "fig.", or "figure"
        # \s+               -> Matches one or more spaces
        # {fig_number}      -> Matches the specific number (e.g., 2)
        # (?![0-9])         -> STOP if the next char is 0-9. (Allows "Fig 2." or "Fig 2a", blocks "Fig 22")
        regex_pattern = re.compile(rf"(?:fig\.?|figure)\s+{fig_number}(?![0-9])", re.IGNORECASE)
        # --- [FIX END] ---

        for i, sentence in enumerate(sentences):
            
            # 2. Scan sentences using the Regex Pattern
            if regex_pattern.search(sentence):
                
                # 3. Expand Context (Logic remains the same)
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
        # (This method remains unchanged)
        if not caption or not full_text:
            return (-1, -1)
            
        start = full_text.find(caption)
        if start != -1:
            return (start, start + len(caption))
        
        def normalize(s): return " ".join(s.lower().split())
        norm_full = normalize(full_text)
        norm_cap = normalize(caption)
        
        start_norm = norm_full.find(norm_cap)
        if start_norm != -1:
            prefix = caption[:20]
            start_approx = full_text.find(prefix)
            if start_approx != -1:
                 return (start_approx, start_approx + len(caption))
                 
        return (-1, -1)