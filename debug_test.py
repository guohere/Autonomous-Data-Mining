import os
import requests
import json
import re
import gc
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

# Import your existing tools
import config
from src.downloader import download_paper, USER_AGENT
from src.pdf_processor import PDFProcessor
from src.extractor import FigureExtractor
from src.text_miner import TextMiner

# --- CONFIGURATION ---
# We use the papers from your logs that failed
TEST_PAPERS = ["2510.07280", "2504.01914"] 
DEBUG_JSONL_PATH = "debug_dataset_fixed.jsonl"
DEBUG_IMAGE_DIR = "debug_images"

# --- GATE KNOWLEDGE BASE ---
GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H",
    "cnot": "CNOT", "cx": "CNOT", "controlled-x": "CNOT", "controlled-not": "CNOT",
    "paulix": "X", "x-gate": "X", "x": "X", "not": "X",
    "pauliy": "Y", "y-gate": "Y", "y": "Y",
    "pauliz": "Z", "z-gate": "Z", "z": "Z", "phase-flip": "Z",
    "measure": "Measurement", "measurement": "Measurement", "meter": "Measurement", "m": "Measurement",
    "toffoli": "Toffoli", "ccx": "Toffoli",
    "swap": "SWAP",
    "s": "S", "s-gate": "S", "s†": "S_dag",
    "t": "T", "t-gate": "T", "t†": "T_dag",
    "rx": "Rx", "ry": "Ry", "rz": "Rz"
}

def clean_gates(raw_list):
    """Normalizes gate names using the knowledge base."""
    cleaned = []
    if not isinstance(raw_list, list): return []
    for item in raw_list:
        g_name = ""
        if isinstance(item, dict): g_name = item.get("gate", "Unknown")
        elif isinstance(item, str): g_name = item
        
        if g_name:
            g_lower = str(g_name).lower().strip()
            if g_lower in GATE_MAPPING:
                cleaned.append(GATE_MAPPING[g_lower])
            else:
                cleaned.append(str(g_name))
    return list(set(cleaned))

# --- FIXED VISION AGENT (Embedded) ---
class VisionAgentFixed:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (8-bit Mode)...")
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                attn_implementation="eager"
            )
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=768*28*28 
            )
            self.yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
            self.no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def get_classification_score(self, image_path, caption):
        torch.cuda.empty_cache()
        gc.collect()
        try:
            image = Image.open(image_path).convert("RGB")
            prompt = f"""Analyze this image. Context Caption: "{caption}"
            Visual Checklist:
            1. POSITIVE SIGNS (Quantum Circuit): Horizontal wire lines, Box gates, Control dots.
            2. NEGATIVE SIGNS (Data Plot): X/Y Axis, Scatter points, Curves, Bar charts.
            Question: Is this strictly a QUANTUM CIRCUIT diagram? Answer strictly Yes or No."""
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=1, return_dict_in_generate=True, output_scores=True, do_sample=False)
            
            yes_score = outputs.scores[0][0][self.yes_token_id].item()
            no_score = outputs.scores[0][0][self.no_token_id].item()
            probs = torch.softmax(torch.tensor([yes_score, no_score]), dim=0)
            return probs[0].item()
        except Exception as e:
            print(f"[Vision Error] Score failed: {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        try:
            image = Image.open(image_path).convert("RGB")
            
            # Use the ROBUST prompt
            prompt = f"""
            You are an expert Quantum Physicist. Analyze this image.
            CONTEXT: Caption: "{caption}"
            
            --- TASK ---
            1. VERIFY: Does it have X/Y Axis ticks? (If yes, return "is_circuit": false)
            2. EXTRACT: If it is a circuit, list gates and qubit count.
            
            --- OUTPUT FORMAT (Strict JSON) ---
            {{
                "is_circuit": true,
                "qubit_count": 3,
                "gates_detected": [ {{"gate": "H"}}, {{"gate": "CNOT"}} ],
                "algorithm": "Shor"
            }}
            OR
            {{
                "is_circuit": false,
                "reasoning": "Plot with axis"
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # === CRITICAL FIX: ISOLATE RESPONSE FROM PROMPT ===
            # We split by "assistant" to ignore the prompt instructions
            if "assistant" in output_text:
                response_text = output_text.split("assistant")[-1]
            else:
                response_text = output_text
                
            clean_text = response_text.replace("```json", "").replace("```", "").strip()
            
            # Regex to find JSON *within the response*
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match:
                return json.loads(json_match.group(0))
            else:
                return {"is_circuit": False, "error": "No JSON found in response", "raw_response": response_text[:200]}

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}

# --- MAIN DEBUG RUN ---
def debug_run():
    print("=== STARTING VISION DEBUG RUN (FIXED) ===")
    print(f"--- Saving Debug Dataset to: {DEBUG_JSONL_PATH} ---")
    
    if os.path.exists(DEBUG_JSONL_PATH): os.remove(DEBUG_JSONL_PATH)
    if not os.path.exists(DEBUG_IMAGE_DIR): os.makedirs(DEBUG_IMAGE_DIR)

    # Use the embedded FIXED agent
    vision = VisionAgentFixed()
    extractor = FigureExtractor()
    miner = TextMiner()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    
    for paper_id in TEST_PAPERS:
        print(f"\n\n>>> PROCESSING PAPER: {paper_id}")
        pdf_path = download_paper(paper_id, session=session)
        if not pdf_path: continue
            
        proc = PDFProcessor(pdf_path)
        full_text = proc.get_full_text()
        figures = extractor.extract_figures(pdf_path, DEBUG_IMAGE_DIR)
        
        print(f"Found {len(figures)} figures.")
        
        for fig in figures:
            print(f"\n   --- Analyzing {fig['figure_number']} ---")
            
            # 1. Classify
            score = vision.get_classification_score(fig['image_path'], fig['caption'])
            print(f"   [SCORE] {score:.4f}")
            
            # Lower threshold for debug to see failures
            if score > 0.2:
                # 2. Extract
                descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                context = " ".join(descriptions)
                
                details = vision.extract_details(fig['image_path'], fig['caption'], context)
                
                # 3. Clean Gates
                raw_gates = details.get('gates_detected', [])
                cleaned_gates = clean_gates(raw_gates)
                
                # 4. Logic Check
                is_valid = details.get("is_circuit", False)
                print(f"   [LOGIC] Valid Circuit? {is_valid}")
                if not is_valid:
                    print(f"   [REASON] {details.get('reasoning', 'No reasoning')}")
                    print(f"   [RAW ERROR] {details.get('raw_response', '')}")

                # 5. Save Entry
                entry_data = {
                    "image_id": os.path.basename(fig['image_path']),
                    "arxiv_id": paper_id,
                    "page_number": fig['page'],
                    "figure_number": fig['figure_number'],
                    "caption": fig['caption'],
                    "quantum_gates": cleaned_gates,
                    "quantum_problem": details.get('algorithm', 'Unknown'),
                    "qubit_count": details.get('qubit_count', 0),
                    "analysis_full": details,
                    "hybrid_score": score,
                    "DEBUG_STATUS": "ACCEPTED" if (score > 0.5 and is_valid) else "REJECTED"
                }

                with open(DEBUG_JSONL_PATH, 'a', encoding='utf-8') as f:
                    json.dump(entry_data, f, ensure_ascii=False)
                    f.write('\n')
                
                if is_valid:
                    print(f"   [SUCCESS] Gates Found: {cleaned_gates}")

    print(f"\n=== DEBUG RUN COMPLETE. CHECK {DEBUG_JSONL_PATH} ===")

if __name__ == "__main__":
    debug_run()