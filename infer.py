import modal
from pydantic import BaseModel
import requests

app = modal.App("fine-tuning-qwen3-0.6B")

image = (
    modal.Image.debian_slim()
    .run_commands("pip install fastapi")
    .pip_install_from_requirements("requirements.txt")
    .env({"HF_HOME": "/.cache/huggingface"})
)

qwen3_06B_volume = modal.Volume.from_name("qwen3-0.6B-model", create_if_missing=True)

class InferenceRequest(BaseModel):
    input_text: str

class InferenceResponse(BaseModel):
    result_text: str


@app.cls(
    image=image,
    gpu="T4",
    volumes={"/.cache/huggingface": qwen3_06B_volume},
)
class Qwen3FineTuner:
    @modal.enter()
    def load_model(self):
        """Load the Qwen3-0.6B model for fine-tuning."""
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        model_id = "Qwen/Qwen3-0.6B"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map="auto",
            cache_dir="/.cache/huggingface",
        )
    
    def run_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        output_ids = self.model.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=512
        )
        
        output_ids =[out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]

    @modal.fastapi_endpoint(method="POST")
    def inference(self, request: InferenceRequest) -> InferenceResponse:
        """Handle inference requests."""
        result_text = self.run_llm(request.input_text)
        return InferenceResponse(result_text=result_text)
    
# To run the app:

@app.local_entrypoint()
def main():
    server = Qwen3FineTuner()
    
    endpoint = server.inference.get_web_url()
    print(f"API endpoint available at: {endpoint}")
    
    req = InferenceRequest(input_text="What is the principle of 'res judicata' in Indian law?")
    
    payload = req.model_dump()
    
    res = requests.post(endpoint, json=payload)
    res.raise_for_status()
    result = InferenceResponse(**res.json())
    
    print("Generated Text:", result.result_text)

