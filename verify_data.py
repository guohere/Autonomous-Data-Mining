import json
import collections

# Config
JSONL_PATH = "data/dataset_63_20251214_2036.jsonl" # UPDATE THIS NAME

def check_data_quality():
    total_entries = 0
    empty_gates_count = 0
    gate_counter = collections.Counter()
    problem_counter = collections.Counter()
    
    print(f"--- Analyzing {JSONL_PATH} ---")
    
    with open(JSONL_PATH, 'r') as f:
        for line in f:
            try:
                entry = json.loads(line)
                total_entries += 1
                
                # 1. Check Gates
                gates = entry.get('quantum_gates', [])
                if not gates:
                    empty_gates_count += 1
                else:
                    # Clean and count individual gates
                    for g in gates:
                        # normalize (e.g., "H gate" -> "H")
                        clean_g = str(g).replace(" gate", "").strip()
                        gate_counter[clean_g] += 1
                
                # 2. Check Problem Type
                problem = entry.get('quantum_problem', 'Unknown')
                problem_counter[problem] += 1
                
            except: pass

    # --- REPORT ---
    print(f"Total Entries: {total_entries}")
    print(f"Entries with NO gates found: {empty_gates_count} ({empty_gates_count/total_entries*100:.1f}%)")
    
    print("\nTop 10 Detected Gates (Are these valid quantum gates?):")
    for gate, count in gate_counter.most_common(10):
        print(f"  {gate}: {count}")
        
    print("\nTop 5 Detected Algorithms/Problems:")
    for prob, count in problem_counter.most_common(5):
        print(f"  {prob}: {count}")

if __name__ == "__main__":
    check_data_quality()