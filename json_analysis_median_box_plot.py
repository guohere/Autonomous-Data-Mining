import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # Seaborn makes boxplots much prettier/easier
import json
import numpy as np

# 1. Load your data
with open('debug_log_20251216_1354.json', 'r') as f:
    data = json.load(f)

# (Using your provided stats to simulate the structure for the demo)
# In reality, load your JSON here as before.
# This dummy data mimics your skewed distribution

df = pd.DataFrame(data)

# Simplify Categories
def categorize_status(status):
    if "ACCEPTED" in status: return "ACCEPTED"
    elif "REJECTED" in status: return "REJECTED"
    return "OTHER"
df['category'] = df['status'].apply(categorize_status)
df = df[df['category'].isin(['ACCEPTED', 'REJECTED'])]

# --- IMPROVEMENT 1: Better Statistics ---
# We add median and quantiles (25%, 75%)
stats = df.groupby('category')['confidence'].agg(
    Count='count',
    Min='min',
    Mean='mean',
    Median='median',
    Max='max',
    Q1=lambda x: x.quantile(0.25),
    Q3=lambda x: x.quantile(0.75)
)

print("--- Better Statistics (Robust to Skew) ---")
print(stats.round(4))

# --- IMPROVEMENT 2: Better Visualization (Box Plot) ---
plt.figure(figsize=(10, 6))

# A Box Plot visualizes the Median (line in middle), the IQR (the box), 
# and the outliers (dots beyond the whiskers).
sns.boxplot(data=df, x='category', y='confidence', palette={'ACCEPTED': 'green', 'REJECTED': 'red'})

plt.title('Confidence Score Ranges: Accepted vs Rejected')
plt.ylabel('Confidence Score')
plt.xlabel('Category')
plt.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('confidence_boxplot.png')
plt.show()

# --- OPTIONAL: Normalized Histogram ---
# If you still want a histogram, use density=True to fix the size difference
plt.figure(figsize=(10, 6))
plt.hist(df[df['category']=='ACCEPTED']['confidence'], bins=20, alpha=0.5, 
         color='green', label='Accepted', density=True, edgecolor='black')
plt.hist(df[df['category']=='REJECTED']['confidence'], bins=20, alpha=0.5, 
         color='red', label='Rejected', density=True, edgecolor='black')
plt.title('Density Distribution (Normalized)')
plt.ylabel('Density (Not Count)')
plt.legend()
plt.show()