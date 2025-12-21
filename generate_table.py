import json
import random

# CONFIGURATION
# ---------------------------------------------------------
JSON_PATH = 'data/dataset_63.json'  # Adjust if needed
NUM_SAMPLES = 5                     # Fits nicely on one page
SEED = 63                           # Same seed as your report
# ---------------------------------------------------------

def clean_latex(text):
    """Escapes special LaTeX characters."""
    chars = {
        "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
        "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"
    }
    for char, escaped in chars.items():
        text = text.replace(char, escaped)
    return text

def generate_table():
    random.seed(SEED)
    
    try:
        with open(JSON_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {JSON_PATH}")
        return

    # Select random samples
    keys = list(data.keys())
    if len(keys) > NUM_SAMPLES:
        sample_keys = random.sample(keys, NUM_SAMPLES)
    else:
        sample_keys = keys

    # HEADER
    print(r"""
\begin{table}[H]
    \centering
    \scriptsize
    \renewcommand{\arraystretch}{1.5}
    \begin{tabular}{@{}p{0.25\linewidth}p{0.15\linewidth}p{0.25\linewidth}p{0.25\linewidth}@{}}
    \toprule
    \textbf{File Name} & \textbf{Algorithm} & \textbf{Detected Gates} & \textbf{Caption (First Description)} \\ \midrule
    """)

    # ROWS
    for key in sample_keys:
        entry = data[key]
        
        # 1. Filename (Shortened for display)
        # e.g., "2402.00118_p3_fig1.png" -> "2402.00118...fig1"
        fname = key.replace("_", "\\_")
        
        # 2. Algorithm
        algo = clean_latex(entry.get('quantum_problem', 'Unknown'))
        
        # 3. Gates (Truncate if too long)
        gates = entry.get('quantum_gates', [])
        gates_str = ", ".join(gates)
        if len(gates_str) > 50:
            gates_str = gates_str[:47] + "..."
        gates_str = clean_latex(gates_str)
        
        # 4. Caption (First description only)
        descriptions = entry.get('descriptions', [])
        caption = descriptions[0] if descriptions else "No caption"
        # Truncate caption to keep table tidy
        if len(caption) > 100:
            caption = caption[:97] + "..."
        caption = clean_latex(caption)

        # Print Row
        print(f"    {fname} & {algo} & {gates_str} & {caption} \\\\ \\cmidrule(l){{1-4}}")

    # FOOTER
    print(r"""
    \end{tabular}
    \caption{Randomly sampled entries extracted from the dataset (Seed 63).}
    \label{tab:sample_data}
\end{table}
    """)

if __name__ == "__main__":
    generate_table()