import os
import json
import base64
from io import BytesIO
from PIL import Image

# --- CONFIGURATION ---
JSON_PATH = "data/dataset_63.json"  # Path to your final dataset
IMAGE_FOLDER = "data/images_63"          # Path to your images folder
OUTPUT_HTML = "validation_report.html"
SAMPLE_SIZE = 25  # How many to check
SEED = 63         # Your Exam ID

# --- HTML TEMPLATE ---
# --- HTML TEMPLATE ---
# NOTE: All CSS brackets are now doubled {{ }} so Python ignores them.
# The Python variables {N}, {SEED}, and {rows} remain single brackets.
html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Dataset Validation Report (Seed 63)</title>
    <style>
        body {{ font-family: sans-serif; background: #f4f4f9; padding: 20px; }}
        h1 {{ text-align: center; color: #333; }}
        .stats {{ text-align: center; margin-bottom: 20px; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; background: white; shadow: 0 1px 3px rgba(0,0,0,0.2); }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; vertical-align: top; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .img-cell {{ width: 400px; text-align: center; }}
        img {{ max-width: 100%; border: 1px solid #ccc; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }}
        .pass {{ color: green; font-weight: bold; }}
        .fail {{ color: red; font-weight: bold; }}
        .meta {{ font-size: 0.9em; color: #555; }}
        .gate-tag {{ display: inline-block; background: #e0e0e0; padding: 2px 6px; margin: 2px; border-radius: 4px; font-size: 0.85em; }}
    </style>
</head>
<body>
    <h1>Validation Set (N={N}) - Seed {SEED}</h1>
    <div class="stats">
        Instructions: Scroll down and check each row. <br>
        Count how many are WRONG (Red Flags). <br>
        Calculate: (Total - Wrong) / Total = Accuracy.
    </div>
    <table>
        <thead>
            <tr>
                <th>#</th>
                <th>Image (Visual Proof)</th>
                <th>Extracted Metadata (Model Output)</th>
                <th>Verdict (Manual)</th>
            </tr>
        </thead>
        <tbody>
            {rows}
        </tbody>
    </table>
</body>
</html>
"""

row_template = """
<tr>
    <td>{idx}</td>
    <td class="img-cell">
        <a href="{img_path}" target="_blank">
            <img src="data:image/png;base64,{img_b64}" alt="Circuit">
        </a>
        <br><small>{filename}</small>
    </td>
    <td>
        <strong>Algorithm/Problem:</strong><br>
        {problem}
        <hr>
        <strong>Detected Gates:</strong><br>
        {gates_html}
        <hr>
        <strong>Context Snippet (Regex Filtered):</strong><br>
        <span class="meta">"{context}..."</span>
    </td>
    <td>
        <div style="margin-bottom: 10px;">
            Is Circuit? <br>
            <input type="checkbox"> Yes / <input type="checkbox"> No
        </div>
        <div style="margin-bottom: 10px;">
            Gates Accurate? <br>
            <input type="checkbox"> Yes / <input type="checkbox"> No
        </div>
        <div>
            Context Matches? <br>
            <input type="checkbox"> Yes / <input type="checkbox"> No
        </div>
    </td>
</tr>
"""

def image_to_base64(path):
    try:
        if not os.path.exists(path): return ""
        with Image.open(path) as img:
            # Resize for thumbnail to keep HTML small
            img.thumbnail((400, 400))
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        return ""

def main():
    import random
    
    # 1. Load Data
    if not os.path.exists(JSON_PATH):
        print(f"Error: {JSON_PATH} not found.")
        return

    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. Random Sample
    all_keys = list(data.keys())
    random.seed(SEED)
    sample_keys = random.sample(all_keys, min(SAMPLE_SIZE, len(all_keys)))

    # 3. Build Rows
    rows_html = ""
    for i, key in enumerate(sample_keys):
        entry = data[key]
        img_path = os.path.join(IMAGE_FOLDER, key)
        img_b64 = image_to_base64(img_path)
        
        # Format Gates
        gates = entry.get('quantum_gates', [])
        gates_html = "".join([f'<span class="gate-tag">{g}</span>' for g in gates]) if gates else "<em>None detected</em>"
        
        # Format Context
        desc = entry.get('descriptions', ["No description found"])
        context_text = desc[0][:200] if desc else "N/A"

        rows_html += row_template.format(
            idx=i+1,
            img_path=img_path,
            img_b64=img_b64,
            filename=key,
            problem=entry.get('quantum_problem', 'Unknown'),
            gates_html=gates_html,
            context=context_text
        )

    # 4. Save HTML
    final_html = html_template.format(
        N=len(sample_keys),
        SEED=SEED,
        rows=rows_html
    )
    
    with open(OUTPUT_HTML, "w", encoding='utf-8') as f:
        f.write(final_html)
    
    print(f"--- SUCCESS ---")
    print(f"Report generated at: {os.path.abspath(OUTPUT_HTML)}")
    print(f"Open this file in Chrome/Firefox to view your validation table.")

if __name__ == "__main__":
    main()