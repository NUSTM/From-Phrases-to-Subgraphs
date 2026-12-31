import torch
import os
try:
    from . import config
    from .utils import read_json, save_json
except ImportError:
    import config
    from utils import read_json, save_json
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

class QuestionDecomposer:
    """
    Class to handle question decomposition using a pre-trained language model.
    """
    def __init__(self, model_name=None, device="cuda"):
        self.model_name = model_name or config.QWEN_MODEL_PATH
        self.device = device
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self):
        """Load the model and tokenizer."""
        print(f"Loading model from {self.model_name}...")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as e:
            print(f"Failed to load model: {e}")
            # Depending on use case, might want to fallback or exit
            raise e

    def inference(self, input_text):
        """
        Run inference on the input text.
        
        Args:
            input_text (str): The prompt text.
            
        Returns:
            str: The generated response.
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded.")
            
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": input_text}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=1024,
            do_sample=False,
            temperature=0.0
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response

def main():
    input_file = config.SEGMENT_INPUT_TEXT
    if not os.path.exists(input_file):
        print(f"Input file {input_file} not found.")
        return

    segment_input_list = read_json(input_file)
    
    decomposer = QuestionDecomposer()
    
    results = []
    print("Running inference...")
    for segment_input in tqdm(segment_input_list):
        if 'input_text' in segment_input:
            response = decomposer.inference(segment_input['input_text'])
            results.append(response)
        
    output_dir = os.path.join(config.CWQ_RESULTS_DIR)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'qwen_0.5B_segment.json')
    
    save_json(output_file, results)
    print(f"Saved results to {output_file}")

if __name__ == "__main__":
    main()
