import os

# --- EXAM CONFIGURATION ---
EXAM_ID = "63"  # Change this if needed
TARGET_IMAGES = 250

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

PAPER_LIST_PATH = os.path.join(DATA_DIR, f"paper_list_{EXAM_ID}.txt")
PDF_CACHE_DIR = os.path.join(DATA_DIR, "downloaded_pdfs")
FINAL_IMAGE_DIR = os.path.join(DATA_DIR, f"images_{EXAM_ID}")
FINAL_JSON_PATH = os.path.join(DATA_DIR, f"dataset_{EXAM_ID}.json")
CSV_OUTPUT_PATH = os.path.join(BASE_DIR, f"paper_list_counts_{EXAM_ID}.csv")

# --- MODEL SETTINGS ---
#VISION_MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
VISION_MODEL_PATH = "Qwen/Qwen2-VL-7B-Instruct"
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

# Create directories if they don't exist
os.makedirs(PDF_CACHE_DIR, exist_ok=True)
os.makedirs(FINAL_IMAGE_DIR, exist_ok=True)