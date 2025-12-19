import json
import matplotlib.pyplot as plt
from collections import Counter
import os

def analyze_algorithms(file_path):
    """
    Reads a JSON file, filters for ACCEPTED papers, counts algorithm frequencies,
    and generates a horizontal bar chart.
    """
    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' was not found.")
        return

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Successfully loaded {len(data)} records. Processing...")
    except json.JSONDecodeError:
        print("Error: Failed to decode JSON.")
        return

    # --- Analysis Logic ---
    algo_counter = Counter()
    accepted_count = 0

    for entry in data:
        if entry.get("status") != "ACCEPTED":
            continue
        
        accepted_count += 1
        
        model_output = entry.get("model_output", {})
        algo = model_output.get("algorithm")

        # Handle cases where algo is a string, a list, or None
        if algo:
            # If it's a list (e.g. ["VQE", "QFT"]), add all unique ones
            if isinstance(algo, list):
                unique_algos = {str(a).strip() for a in algo if a}
                algo_counter.update(unique_algos)
            # If it's a single string, just add it
            elif isinstance(algo, str):
                clean_algo = algo.strip()
                if clean_algo:
                    algo_counter[clean_algo] += 1

    # --- Output Text Results ---
    print(f"\nAnalysis Complete.")
    print(f"Found {accepted_count} accepted papers.")
    print(f"Total unique algorithms found: {len(algo_counter)}")
    
    top_10 = algo_counter.most_common(10)
    
    print("\n--- Top 10 Most Frequent Algorithms ---")
    print(f"{'Rank':<5} {'Algorithm':<40} {'Count':<10}")
    print("-" * 60)
    for i, (name, count) in enumerate(top_10, 1):
        print(f"{i:<5} {name:<40} {count:<10}")

    # --- Visualization (Horizontal Bar Chart) ---
    if top_10:
        plot_algorithms(top_10)

def plot_algorithms(top_data):
    """
    Plots a horizontal bar chart for the top algorithms.
    """
    # Unzip data
    names, counts = zip(*top_data)
    
    # Reverse lists so the #1 rank appears at the top of the chart
    names = list(reversed(names))
    counts = list(reversed(counts))

    plt.figure(figsize=(10, 8)) # Taller figure to accommodate names
    bars = plt.barh(names, counts, color='lightcoral', edgecolor='black', zorder=3)
    
    plt.title('Top 10 Quantum Algorithms in Accepted Papers', fontsize=14)
    plt.xlabel('Frequency (Number of Papers)', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7, zorder=0)
    
    # Add count numbers to the right of each bar
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.5, bar.get_y() + bar.get_height()/2., 
                 f'{int(width)}', 
                 ha='left', va='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig('top_10_algorithms.png')
    print("\nPlot saved as 'top_10_algorithms.png'")

# --- Usage ---
if __name__ == "__main__":
    # Replace with your actual file name
    analyze_algorithms('debug_log_20251218_0727.json')