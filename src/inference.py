"""
Inference pipeline for MMD2PAL-7b.

Supports bidirectional translation via explicit direction parameter.

Usage:
    from src.inference import MMD2PALPipeline

    pipe = MMD2PALPipeline("./checkpoints")

    # Mermaid → PAL
    pal = pipe.translate(mermaid_code, direction="mmd2pal")

    # PAL → Mermaid
    mmd = pipe.translate(pal_code, direction="pal2mmd")

Or from CLI:
    python src/inference.py --input "graph TD..." --direction mmd2pal
    python src/inference.py --input "∀x∈V..." --direction pal2mmd
"""

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    ModelConfig,
    QLoRAConfig,
    SYSTEM_PROMPT_MMD_TO_PAL,
    SYSTEM_PROMPT_PAL_TO_MMD,
)

DIRECTION_PROMPTS = {
    "mmd2pal": SYSTEM_PROMPT_MMD_TO_PAL,
    "pal2mmd": SYSTEM_PROMPT_PAL_TO_MMD,
}


class MMD2PALPipeline:
    def __init__(
        self,
        adapter_path: str,
        base_model: str | None = None,
        load_in_4bit: bool = True,
    ):
        model_cfg = ModelConfig()
        base = base_model or model_cfg.base_model

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ) if load_in_4bit else None

        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_path,
            trust_remote_code=True,
        )

        base_model_obj = AutoModelForCausalLM.from_pretrained(
            base,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base_model_obj, adapter_path)
        self.model.eval()

    def translate(
        self,
        text: str,
        direction: str = "mmd2pal",
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        do_sample: bool = True,
    ) -> str:
        if direction not in DIRECTION_PROMPTS:
            raise ValueError(f"direction must be 'mmd2pal' or 'pal2mmd', got '{direction}'")

        system = DIRECTION_PROMPTS[direction]
        chat = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        inputs = self.tokenizer(chat, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MMD2PAL-7b inference")
    parser.add_argument("--input",        type=str, required=True)
    parser.add_argument("--direction",    type=str, default="mmd2pal",
                        choices=["mmd2pal", "pal2mmd"])
    parser.add_argument("--adapter_path", type=str, default="./checkpoints")
    parser.add_argument("--max_tokens",   type=int, default=512)
    parser.add_argument("--temperature",  type=float, default=0.1)
    args = parser.parse_args()

    pipe = MMD2PALPipeline(args.adapter_path)
    result = pipe.translate(args.input, args.direction, args.max_tokens, args.temperature)
    print(result)


if __name__ == "__main__":
    main()
