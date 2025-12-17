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
            # Load in 4-bit to fit on DC 1.07 GPUs (approx 12-16GB VRAM usage)
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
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
                max_pixels=512*28*28 # Increased slightly for better gate recognition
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
            # Encode word with and without leading space to catch all token variations
            for c in [word, " " + word]:
                tokens = tokenizer.encode(c, add_special_tokens=False)
                if len(tokens) == 1: 
                    ids.append(tokens[0])
        return list(set(ids))

    def _clear_memory(self):
        """Force garbage collection to prevent VRAM fragmentation."""
        gc.collect()
        torch.cuda.empty_cache()

    def _repair_json(self, json_str):
        """
        Aggressively cleans VLM output to ensure valid JSON.
        """
        # Remove Markdown fences
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        
        # specific fix: Qwen sometimes outputs Python bools
        json_str = json_str.replace(": True", ": true").replace(": False", ": false")
        
        # Attempt to find the first outer bracket if there is extra chat text
        match = re.search(r"(\{.*\})", json_str, re.DOTALL)
        if match: 
            json_str = match.group(1)
        
        if not json_str.strip().endswith("}"):
        # Try to find the last valid list item and close it
        # This is a 'heuristic' fix for cut-off lists
            if '"gates": [' in json_str:
                # Cut off everything after the last comma to be safe
                last_comma = json_str.rfind(",")
                if last_comma > -1:
                    json_str = json_str[:last_comma] + "]}"
                else:
                    json_str += "]}"  

        # Regex to fix trailing commas before closing braces (common LLM error)
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        
        return json_str

    def get_classification_score(self, image_path, caption):
        """
        Determines if an image is a Quantum Circuit using strictly VISUAL definitions.
        Returns a float score (0.0 to 1.0).
        """
        self._clear_memory()
        
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- IMPROVED PROMPT: VISUAL GATEKEEPER ---
            # This prompt forces the model to reject plots, graphs, and flowcharts.

            
            prompt = f"""
            Context: {caption[:200]}
            
            Task: Determine if this image is a PURE Quantum Circuit Diagram.
            
            Criteria for YES (Pure Circuit):
            1. The image MUST be DOMINATED (>80% area) by horizontal qubit wires and gates.
            2. MUST show Time flows left-to-right.
            3. MUST show discrete gate symbols (H, X, CNOT dots) placed ON the wires.
            
            Criteria for NO (Reject Mixed Figures and other Figures):
            - REJECT if the image contains Graph Neural Networks (nodes connected by messy diagonal lines).
            - REJECT if the image contains XY data plots, bar charts, or performance graphs.
            - REJECT if it is a high-level system architecture (e.g., "HPC-QC integrated system" diagrams).
            - REJECT if the circuit is just a small sub-panel ((a) Circuit, (b) Plot).
            - REJECT if It is a data plot (X/Y axes with numbers).
            - REJECT if It is a standard flowchart (boxes connected by arrows in loops).
            - REJECT if It is a 3D hardware photo.
            - REJECT if It is a Bloch sphere representation.
            
            Look at the image provided. Is this strictly a pure quantum circuit diagram? 
            Answer strictly Yes or No.
            """
            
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
                
                # Get logits for the very last token generated
                next_token_logits = outputs.logits[0, -1, :]
                probs = F.softmax(next_token_logits, dim=0)
                
                # Sum probabilities of all "Yes" variations vs "No" variations
                pos_score = probs[self.pos_token_ids].sum().item()
                neg_score = probs[self.neg_token_ids].sum().item()
                
                # Normalization
                total = pos_score + neg_score
                vision_score = pos_score / total if total > 0 else 0.0

            # STRICT RETURN: No text keyword bonuses. Vision is King.
            return max(0.0, min(1.0, vision_score))

        except Exception as e:
            print(f"[Classification Error] {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        """
        HYBRID RAG EXTRACTION:
        Uses the VLM to look at the image + read the paper context simultaneously.
        Extracts Algorithm Name, Problem Description, and Gates.
        """
        self._clear_memory()
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- IMPROVED PROMPT: CONTEXT STUFFING ---
            prompt = f"""
            You are an expert Quantum Computing Researcher.
            
            Input Data:
            1. IMAGE: A pure quantum circuit.
            2. CAPTION: "{caption[:300]}"
            3. PAPER EXCERPT: "{paper_context[:1000]}"
            
            Task: Extract technical details into a JSON object.
            
            Fields Required:
            - "algorithm": The specific name of the algorithm (e.g., "Grover", "VQE", "QFT", "Teleportation"). If unknown, infer from the gate structure.
            - "problem_description": A 1-sentence summary of what this specific circuit solves, based on the text provided.
            - "gates": A list of all gate labels visible in the image (e.g., ["H", "CNOT", "Rx", "Measure"]). 
            
            Output strictly valid JSON:
            {{
                "is_circuit": true,
                "algorithm": "...",
                "problem_description": "...",
                "gates": ["..."]
            }}
            """
            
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
            
            # Generate the JSON response
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            
            generated_ids = outputs[0][len(inputs.input_ids[0]):]
            response_text = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            # Parse JSON
            clean_str = self._repair_json(response_text)
            
            try:
                data = json.loads(clean_str)
            except json.JSONDecodeError:
                # Fallback: try python literal eval if JSON fails
                try: 
                    data = ast.literal_eval(clean_str)
                except: 
                    return {
                        "is_circuit": False, 
                        "reasoning": "JSON Parsing Failed", 
                        "raw_output": response_text
                    }

            if not isinstance(data, dict):
                return {"is_circuit": False, "reasoning": "Output not a Dict"}

            # Cleanup Gates
            if "gates" in data and isinstance(data["gates"], list):
                # Simple filter to remove hallucinations or overly long text in gate lists
                data["gates"] = [str(g) for g in data["gates"] if len(str(g)) < 20]

            return data

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}