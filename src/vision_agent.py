import torch
import torch.nn.functional as F
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import gc
import re
import config
import ast
import random
import numpy as np

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (Low-VRAM Mode)...")
        try:
            # Load in 4-bit to fit on DC 1.07 GPUs
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True
            )
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH,
                min_pixels=256*28*28,
                max_pixels=512*28*28 
            )

            # Pre-compute token IDs for Yes/No probability check
            self.pos_token_ids = self._get_token_ids(["Yes", "yes", "True", "true"])
            self.neg_token_ids = self._get_token_ids(["No", "no", "False", "false"])

        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def _get_token_ids(self, word_list):
        tokenizer = self.processor.tokenizer
        ids = []
        for word in word_list:
            for c in [word, " " + word]:
                tokens = tokenizer.encode(c, add_special_tokens=False)
                if len(tokens) == 1: 
                    ids.append(tokens[0])
        return list(set(ids))

    def _clear_memory(self):
        gc.collect()
        torch.cuda.empty_cache()

    def _repair_json(self, json_str):
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        json_str = json_str.replace(": True", ": true").replace(": False", ": false")
        match = re.search(r"(\{.*\})", json_str, re.DOTALL)
        if match: json_str = match.group(1)
        if not json_str.strip().endswith("}"):
            if '"gates": [' in json_str:
                last_comma = json_str.rfind(",")
                if last_comma > -1: json_str = json_str[:last_comma] + "]}"
                else: json_str += "]}"  
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        return json_str

    def _run_vlm_check(self, image, prompt):
        """Helper to run a simple Yes/No check."""
        messages = [
            {
                "role": "user", 
                "content": [
                    {"type": "image", "image": image}, 
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            next_token_logits = outputs.logits[0, -1, :]
            probs = F.softmax(next_token_logits, dim=0)
            pos_score = probs[self.pos_token_ids].sum().item()
            neg_score = probs[self.neg_token_ids].sum().item()
            
            total = pos_score + neg_score
            score = pos_score / total if total > 0 else 0.0
        return score

    def detect_plots_poison_pill(self, image):
        """
        Stage 2: The Critic (Generic/Structural Version).
        Rejects images based on GEOMETRIC and STRUCTURAL violations, 
        rather than just specific categories.
        """
        prompt = """
        Task: Identify if this image VIOLATES the strict visual topology of a Quantum Circuit.
        
        A Quantum Circuit MUST consist of continuous horizontal lines (rails) representing qubits.
        
        Answer YES (Reject) if the image shows ANY of these Structural Violations:
        
        1. **Violation: Graph-like Topology**
           - Objects are connected by arrows moving in arbitrary directions (diagonal, vertical, curved loops).
           - It looks like a network, state machine, or flowchart (nodes + edges) rather than parallel rails.
           - (This catches State Transition Diagrams and Flowcharts).
           
        2. **Violation: Coordinate Systems**
           - Contains X/Y axes, numerical tick marks, grids, or continuous function curves.
           - (This catches Plots, Histograms, and Heatmaps).
           
        3. **Violation: Text/Symbol Density**
           - The image is dominated by large blocks of mathematical equations, fraction bars, or alphanumeric code.
           - (This catches Inference Rules and Algorithms).
        
        CRITICAL EXCEPTION:
        - Do NOT reject if the "text" is just small labels inside square gate boxes on a horizontal line.
        
        Answer YES if any violation is present. Answer NO only if it is a valid Rail-based Circuit.
        """
        return self._run_vlm_check(image, prompt)

    def get_classification_score(self, image_path, caption):
        """
        2-Stage Filter:
        1. Is it a circuit? (Must be > 0.5)
        2. Is it a plot? (Must be < 0.5) -> Poison Pill
        """
        self._clear_memory()
        
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- STAGE 1: Positive Identification ---
            circuit_prompt = f"""
            Context: {caption[:200]}
            Task: Is this image a QUANTUM CIRCUIT DIAGRAM?
            
            Visual Definition of a Quantum Circuit:
                1. It MUST have horizontal lines (wires) representing qubits, running from left to right.
                2. It MUST have discrete symbols (boxes with letters like H, X, Z; or control dots joined by vertical lines) placed specifically ON these horizontal lines.
                3. It represents a sequence of operations over time.
            
            Based strictly on the visual features, is this image a Quantum Circuit Diagram?
            Answer with one word: Yes or No.
            """
            
            circuit_score = self._run_vlm_check(image, circuit_prompt)
            
            # Optimization: If it's definitely not a circuit, return early
            if circuit_score < 0.2:
                return circuit_score

            # --- STAGE 2: The Poison Pill (Negative Identification) ---
            # If the model thinks it might be a circuit (score > 0.2), 
            # we check if it was fooled by a plot next to a circuit.
            plot_score = self.detect_plots_poison_pill(image)
            
            # If it looks like a plot (>50%), we nuke the score
            if plot_score > 0.5:
                # Penalize heavily. 
                # If plot_score is 0.9 (definitely a plot), final score becomes tiny.
                final_score = circuit_score * (1.0 - plot_score)
                print(f"   [Poison Pill] Circuit: {circuit_score:.2f} | Plot Detected: {plot_score:.2f} -> Final: {final_score:.2f}")
                return final_score

            return circuit_score

        except Exception as e:
            print(f"[Classification Error] {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        self._clear_memory()
        try:
            image = Image.open(image_path).convert("RGB")
            
            prompt = f"""
            You are an expert Quantum Computing Researcher.
            Input Data:
            1. IMAGE: A pure quantum circuit.
            2. CAPTION: "{caption[:300]}"
            3. PAPER EXCERPT: "{paper_context[:1000]}"
            
            Task: Extract technical details into a JSON object.
            Fields:
            - "algorithm": Name of the algorithm (e.g., "Grover", "VQE").
            - "problem_description": 1-sentence summary of what this circuit solves.
            - "gates": A list of all gate labels visible (e.g., ["H", "CNOT"]).
            
            Output strictly valid JSON:
            {{ 
                "is_circuit": true, 
                "algorithm": "...", 
                "problem_description": "...", 
                "gates": ["..."] 
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            
            response_text = self.processor.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            clean_str = self._repair_json(response_text)
            
            try:
                data = json.loads(clean_str)
            except: 
                try: data = ast.literal_eval(clean_str)
                except: return {"is_circuit": False, "reasoning": "JSON Parsing Failed"}

            if "gates" in data and isinstance(data["gates"], list):
                data["gates"] = [str(g) for g in data["gates"] if len(str(g)) < 20]

            return data

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}