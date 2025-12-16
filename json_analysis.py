import pandas as pd
import matplotlib.pyplot as plt
import json

# 1. Load the data
# Replace 'your_file.json' with your actual file path
try:
    with open('debug_log_20251216_1354.json', 'r') as f:
        data = json.load(f)
except FileNotFoundError:
    # Using the provided snippet as a fallback variable for demonstration
    data = [
        {"paper_id": "arXiv:2501.05616", "figure": "P2-Fig1", "status": "REJECTED_LOW_CONF (0.29)", "confidence": 0.2911},
        {"paper_id": "arXiv:2501.05616", "figure": "P2-Fig2", "status": "ACCEPTED", "confidence": 0.9263}
    ]

# 2. Convert to DataFrame
df = pd.DataFrame(data)

# 3. Simplify Categories (Group by 'ACCEPTED' vs 'REJECTED')
def categorize_status(status):
    if "ACCEPTED" in status:
        return "ACCEPTED"
    elif "REJECTED" in status:
        return "REJECTED"
    return "OTHER"

df['category'] = df['status'].apply(categorize_status)

# Filter out 'OTHER' if necessary
df_filtered = df[df['category'].isin(['ACCEPTED', 'REJECTED'])]

# 4. Calculate Statistics (Min, Max, Count)
stats = df_filtered.groupby('category')['confidence'].agg(['min', 'max', 'count', 'mean'])
print("--- Statistics ---")
print(stats)

# 5. Visualize Histogram
plt.figure(figsize=(10, 6))

# Plot Accepted
plt.hist(
    df_filtered[df_filtered['category'] == 'ACCEPTED']['confidence'],
    bins=20, alpha=0.6, label='Accepted', color='green', edgecolor='black'
)

# Plot Rejected
plt.hist(
    df_filtered[df_filtered['category'] == 'REJECTED']['confidence'],
    bins=20, alpha=0.6, label='Rejected', color='red', edgecolor='black'
)

plt.title('Distribution of Confidence Scores: Accepted vs Rejected')
plt.xlabel('Confidence Score')
plt.ylabel('Frequency')
plt.legend()
plt.grid(axis='y', alpha=0.3)

# Save or show
plt.savefig('confidence_histogram.png')
plt.show()