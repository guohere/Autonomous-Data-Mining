import json
from collections import Counter
import os
import matplotlib.pyplot as plt

def plot_top_gates(gate_counts):
    """
    Plots a bar chart of the top 10 quantum gates.
    
    Args:
        gate_counts (list): A list of tuples (gate, count).
    """
    # Unzip the data into two lists: gates and frequencies
    # gate_counts looks like: [('H', 109), ('CNOT', 75), ...]
    if not gate_counts:
        print("No data to plot.")
        return

    gates, counts = zip(*gate_counts)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(gates, counts, color='skyblue', edgecolor='black', zorder=3)
    
    # Styling
    plt.title('Top 10 Most Frequent Quantum Gates in Accepted Papers', fontsize=14)
    plt.xlabel('Quantum Gate', fontsize=12)
    plt.ylabel('Frequency (Number of Papers)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
    
    # Add count numbers above each bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                 f'{int(height)}',
                 ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('top_10_gates.png') # Save to file
    print("Plot saved as 'top_10_gates.png'")

def analyze_quantum_gates(file_path):
    """
    Reads a JSON file, filters for ACCEPTED papers, and counts gate frequencies.
    """
    # 1. Check if file exists
    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' was not found.")
        return

    try:
        # 2. Load the JSON file
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        print(f"Successfully loaded {len(data)} records. Processing...")

    except json.JSONDecodeError:
        print("Error: Failed to decode JSON. Please check the file format.")
        return

    # 3. Initialize Counter
    gate_counter = Counter()
    accepted_count = 0

    # 4. Iterate and Count
    for entry in data:
        # Filter for Accepted status
        if entry.get("status") != "ACCEPTED":
            continue
        
        accepted_count += 1
        
        # Extract gates safely
        model_output = entry.get("model_output", {})
        gates = set(model_output.get("gates", []))
        
        # Normalize to uppercase and update counter
        if gates:
            clean_gates = [str(g).upper() for g in gates if g]
            gate_counter.update(clean_gates)

    # 5. Output Results
    print(f"\nAnalysis Complete.")
    print(f"Found {accepted_count} accepted papers.")
    print(f"Total unique gates found: {len(gate_counter)}")
    print("\n--- Top 10 Most Frequent Quantum Gates ---")
    print(f"{'Rank':<5} {'Gate':<10} {'Count':<10}")
    print("-" * 30)
    
    return gate_counter.most_common(10)
        

# --- Usage ---
# Replace 'data.json' with the actual path to your file
if __name__ == "__main__":
    top_10 = analyze_quantum_gates('debug_log_20251218_0727.json')
    # Print text results (as you already do)
    for i, (gate, count) in enumerate(top_10, 1):
        print(f"{i:<5} {gate:<10} {count:<10}")

    # CALL THE PLOTTING FUNCTION
    plot_top_gates(top_10)