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
        Specifically looks for DATA PLOTS to Reject them.
        Returns: High score if it IS a plot (Bad for us).
        """
        prompt = """
        Analyze this image for scientific data plotting artifacts.
        
        Answer YES if the image contains:
        1. X/Y Data Plots, Bar Charts, Histograms, or Heatmaps.
        2. STANDALONE Mathematical Inference Rules (lines with text above/below that are NOT wires).
        3. State Machines (circles connected by curved arrows).
        4. High-level Block Diagrams (system architecture without qubits).
        
        CRITICAL EXCEPTION:
        - Do NOT answer Yes if the "math" is just a label inside a square Gate Box (e.g. Rz(theta), |0>). 
        - Math acting as gate parameters is VALID.
        
        Answer NO if it is a circuit, even if it has math labels on the gates.
        """
        return self._run_vlm_check(image, prompt)

    def get_classification_score(self, image_path, caption):
        """
        2-Stage Filter:
        1. Is it a circuit? (Must be > 0.5)
        2. Is it a plot? (Must be < 0.5) -> Poison Pill
        """
        self._clear_memory()
        details = {"circuit_score": 0.0, "plot_score": 0.0, "final_score": 0.0}

        try:
            if isinstance(image_path, str):
                image = Image.open(image_path).convert("RGB")
            else:
                image = image_path.convert("RGB")
            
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
            details["circuit_score"] = circuit_score

            # Optimization: If it's definitely not a circuit, return early
            if circuit_score < 0.2:
                return circuit_score

            # --- STAGE 2: The Poison Pill (Negative Identification) ---
            # If the model thinks it might be a circuit (score > 0.2), 
            # we check if it was fooled by a plot next to a circuit.
            plot_score = self.detect_plots_poison_pill(image)
            details["plot_score"] = plot_score

            # If it looks like a plot (>50%), we nuke the score
            if plot_score > 0.5:
                # Penalize heavily. 
                # If plot_score is 0.9 (definitely a plot), final score becomes tiny.
                final_score = circuit_score * (1.0 - plot_score)
                print(f"   [Poison Pill] Circuit: {circuit_score:.2f} | Plot Detected: {plot_score:.2f} -> Final: {final_score:.2f}")
                return final_score, details

            return circuit_score, details

        except Exception as e:
            print(f"[Classification Error] {e}")
            return 0.0, details

    def extract_details(self, image_path, caption, paper_context):
        """
        Analyzes an image to extract quantum gates and algorithm details.

        Parameters
        ----------
        image_path : str
            Local path to the image file.
        caption : str
            The figure caption extracted from the PDF.
        paper_context : str
            Surrounding text context from the paper.

        Returns
        -------
        dict
            A dictionary containing keys 'is_circuit', 'quantum_problem',
            'gates', and 'reasoning'.
        """
        self._clear_memory()
        try:
            if isinstance(image_path, str):
                image = Image.open(image_path).convert("RGB")
            else:
                image = image_path.convert("RGB")

            prompt = f"""
            You are an expert Quantum Computing Researcher.
            Input Data:
            1. IMAGE: A quantum circuit diagram.
            2. CAPTION: "{caption[:300]}"
            3. PAPER CONTEXT: "{paper_context[:1000]}"

            Task: Analyze the image and text to identify the specific quantum algorithm or protocol
            and the quantum gates.

            Step 1: REASONING (Internal Thought Process)
            - Look at the gate sequence (e.g., Hadamard -> Oracle -> Diffusion operator suggests Grover's).
            - Look at specific gate labels (e.g., "U_f", "QFT", "Syndrome").
            - Check the text for algorithm names (e.g., "VQE", "Shor", "Teleportation").
            - If the text mentions a specific application (e.g., "ground state energy"), note it.

            Step 2: SUMMARIZATION (Final Output)
            - Combine your reasoning into a single string for "quantum_problem".
            - FORMAT: "[Algorithm Name]: [What it solves/does]"
            - FORBIDDEN: Do not use generic terms like "Quantum Circuit" or "Schematic" unless absolutely nothing else is known.

            Output strictly valid JSON:
            {{
                "is_circuit": true, 
                "reasoning": "...",
                "quantum_problem": "...",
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