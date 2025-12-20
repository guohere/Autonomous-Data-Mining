import re
from typing import Tuple, List

class TextMiner:
    def extract_context(self, full_text: str, fig_number: int, context_sentences: int = 1) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Finds occurrences of 'Fig. X' and extracts complete sentences surrounding it.
        
        Args:
            full_text (str): The entire paper text.
            fig_number (int): The figure number to find.
            context_sentences (int): How many sentences before/after to include.
                                     Default 1 (captures previous, current, and next sentence).
        """
        descriptions = []
        positions = []
        
        # 1. Identify Sentence Boundaries
        # We look for punctuation (.!?) followed by space/newline.
        # We use negative lookbehind (?<!) to avoid splitting on common abbreviations like "Fig.", "Eq.", "al."
        # This is a heuristic; for perfect results, use Spacy or NLTK, but this works well for a lightweight script.
        sentence_split_pattern = r'(?<!Fig)(?<!Eq)(?<!al)(?<!e\.g)(?<!i\.e)[.!?]\s+'
        
        # Find all sentence ending positions
        # We add 0 (start) and len(text) (end) to the boundaries
        boundaries = [0] + [m.end() for m in re.finditer(sentence_split_pattern, full_text)] + [len(full_text)]
        boundaries = sorted(list(set(boundaries)))

        # 2. Find Figure Matches
        pattern_str = rf"\b(?:fig\.?|figure)\s*{fig_number}(?!\d)"
        
        for match in re.finditer(pattern_str, full_text, re.IGNORECASE):
            match_start = match.start()
            
            # 3. Locate which sentence contains the match
            # Find index i where boundaries[i] <= match_start < boundaries[i+1]
            current_sent_idx = -1
            for i in range(len(boundaries) - 1):
                if boundaries[i] <= match_start < boundaries[i+1]:
                    current_sent_idx = i
                    break
            
            if current_sent_idx != -1:
                # 4. Expand Context (Previous + Current + Next)
                # Ensure we don't go out of bounds (max/min)
                start_idx = max(0, current_sent_idx - context_sentences)
                end_idx = min(len(boundaries) - 1, current_sent_idx + context_sentences + 1)
                
                # Get the character positions from the boundaries list
                char_start = boundaries[start_idx]
                char_end = boundaries[end_idx]
                
                # Extract the raw snippet
                raw_snippet = full_text[char_start:char_end]
                
                # 5. Clean and Refine
                # Strip whitespace to get clean text, but adjust indices to match
                stripped_snippet = raw_snippet.strip()
                
                # Calculate exact start/end in full_text after stripping
                leading_spaces = raw_snippet.find(stripped_snippet)
                final_start = char_start + leading_spaces
                final_end = final_start + len(stripped_snippet)
                
                # 6. Deduplication
                # If we have multiple references in the same paragraph, we might extract the same chunk twice.
                # We check if this exact range is already in our list.
                if not positions or positions[-1] != (final_start, final_end):
                    # Clean up newlines for the CSV/JSON text field
                    clean_text = stripped_snippet.replace('\n', ' ').replace('  ', ' ')
                    descriptions.append(clean_text)
                    positions.append((final_start, final_end))
            
        return descriptions, positions

    def find_caption_position(self, full_text: str, caption: str) -> Tuple[int, int]:
        # (Your existing implementation is fine here)
        if not caption or not full_text:
            return (-1, -1)
        start = full_text.find(caption)
        if start != -1:
            return (start, start + len(caption))
        
        # Fallback: simple normalization match
        def normalize(s): return " ".join(s.lower().split())
        norm_full = normalize(full_text)
        norm_cap = normalize(caption)
        start_norm = norm_full.find(norm_cap)
        
        if start_norm != -1:
            # Heuristic map back (approximate)
            prefix = caption[:20]
            start_approx = full_text.find(prefix)
            if start_approx != -1:
                 return (start_approx, start_approx + len(caption))
                 
        return (-1, -1)