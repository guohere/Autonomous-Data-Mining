import pandas as pd

# 1. Load the data with specific parameters to handle the extra column
# header=None:  Don't use the first row as column names (since it only has 2 cols).
# skiprows=1:   Skip the first row entirely (the file header).
# names=[...]:  Manually define the 3 column names.
try:
    df = pd.read_csv(
        'paper_list_counts_63.csv', 
        header=None, 
        skiprows=1, 
        names=['Arxiv ID', 'Extracted Images', 'Status']
    )
except FileNotFoundError:
    print("Error: File not found.")
    df = pd.DataFrame()

if not df.empty:
    # Ensure 'Extracted Images' is numeric
    df['Extracted Images'] = pd.to_numeric(df['Extracted Images'], errors='coerce').fillna(0)

    # 2. Define the categorization logic
    def get_category(row):
        count = row['Extracted Images']
        status = str(row['Status']).strip() if pd.notna(row['Status']) else ""
        
        # Priority 1: Check for explicit Error Statuses
        if status == 'Download Failed':
            return 'Download Failed'
        
        if status == 'No raw figures found':
            return 'No raw figures found'
        
        # Priority 2: Valid Figures
        if count > 0:
            return 'Found Valid Figures'
        
        # Priority 3: Handling 0 count
        # "Third column is blank means not being processed"
        if count == 0 and status == "":
            return 'Not Being Processed'
            
        # Fallback: Processed but found 0 (and not one of the errors above)
        return 'Found 0 Valid Figures'

    # 3. Apply the logic
    df['Group'] = df.apply(get_category, axis=1)

    # 4. Calculate Statistics
    stats = df['Group'].value_counts()
    
    print("-" * 30)
    print("Statistics Report")
    print("-" * 30)
    print(stats)