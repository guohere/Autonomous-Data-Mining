import re
from typing import Tuple, List

class TextMiner:
    def extract_context(self, full_text: str, fig_number: int) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Finds occurrences of 'Fig. X' and extracts the COMPLETE sentence containing it.
        
        Returns:
            1. List of full sentences (descriptions).
            2. List of (start, end) tuples (text positions) matching the original text exactly.
        """
        descriptions = []
        positions = []
        
        # Matches: "Fig. 1", "Figure 1", "Fig 1" (case insensitive)
        # (?!\d) ensures "Fig 1" doesn't match "Fig 10"
        pattern_str = rf"\b(?:fig\.?|figure)\s*{fig_number}(?!\d)"
        
        # We iterate over all matches of the figure reference
        for match in re.finditer(pattern_str, full_text, re.IGNORECASE):
            
            # 1. Find Start of Sentence
            # Search backwards from the match for the nearest sentence ending (. ? !)
            # We use rfind to look backwards. If not found, start at 0.
            # We look for a period followed by space, or just start of text.
            preceding_text = full_text[:match.start()]
            
            # Find the last occurrence of a sentence terminator (.?!) 
            # This regex looks for punctuation followed by whitespace (to avoid splitting 3.14)
            sent_start_match = list(re.finditer(r'[.?!]\s', preceding_text))
            
            if sent_start_match:
                # The sentence starts after the punctuation found
                start_idx = sent_start_match[-1].end()
            else:
                # No preceding punctuation; must be start of text
                start_idx = 0

            # 2. Find End of Sentence
            # Search forwards from the match for the nearest terminator
            # We search starting from match.end()
            remaining_text = full_text[match.end():]
            sent_end_match = re.search(r'[.?!](?=\s|$)', remaining_text)
            
            if sent_end_match:
                # Calculate absolute end index
                # match.end() is where we started looking + relative end index + 1 for the dot itself
                end_idx = match.end() + sent_end_match.end()
            else:
                # No terminator found; go to end of text
                end_idx = len(full_text)

            # 3. Extract and Clean
            raw_sentence = full_text[start_idx:end_idx]
            clean_sentence = raw_sentence.replace("\n", " ").strip()
            
            # Only add if it's a unique sentence (to avoid duplicates if "Fig 1" appears twice in one sentence)
            if clean_sentence and clean_sentence not in descriptions:
                descriptions.append(clean_sentence)
                positions.append((start_idx, end_idx))
            
        return descriptions, positions