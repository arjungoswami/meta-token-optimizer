from transformers import AutoModelForCausalLM, AutoTokenizer
from langgraph.graph import StateGraph
import torch

class ProxyResearchLoop:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16, device_map="cpu")  # tiny proxy

    def run_hypothesis_task(self, text_snippet: str):
        inputs = self.tokenizer(text_snippet, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=80)
        hyp = self.tokenizer.decode(outputs[0])
        # Simple quality proxy: lower perplexity + higher output entropy diversity
        return len(inputs["input_ids"][0]), hyp