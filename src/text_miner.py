import re
from typing import Tuple, List

class TextMiner:
    def extract_context(self, full_text: str, fig_number: int) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Finds occurrences of 'Fig. X' in the main text.
        Returns:
            1. List of text snippets (descriptions).
            2. List of (start, end) tuples (text positions).
        """
        descriptions = []
        positions = []
        
        # Matches: "Fig. 1", "Figure 1", "Fig 1" (case insensitive)
        # (?!\d) ensures "Fig 1" doesn't match "Fig 10"
        pattern_str = rf"\b(?:fig\.?|figure)\s*{fig_number}(?!\d)"
        
        for match in re.finditer(pattern_str, full_text, re.IGNORECASE):
            # Extract context window (e.g., 200 chars before/after)
            start_idx = max(0, match.start() - 200)
            end_idx = min(len(full_text), match.end() + 200)
            
            snippet = full_text[start_idx:end_idx].replace("\n", " ").strip()
            descriptions.append(snippet)
            positions.append((start_idx, end_idx))
            
        return descriptions, positions