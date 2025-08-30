from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os
from typing import Tuple


def load_model_and_tokenizer(
    model_name: str,
    load_in_4bit: bool = False,
    dtype: str = "float16",
    device_map: str = "auto",
) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load tokenizer and model with options for 4-bit quantization."""
    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    kwargs = {}
    token = os.environ.get("HF_TOKEN", None)  # for gated models like LLaMA-2
    if token:
        # new + legacy param names (transformers changed over time)
        kwargs["token"] = token
        kwargs["use_auth_token"] = token

    quant_args = {}
    if load_in_4bit:
        quant_args.update(
            dict(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
            )
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    if tokenizer.pad_token is None:
        # For LLaMA, use EOS as PAD to allow batch padding
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        **quant_args,
        **kwargs,
    )
    try:
        model.config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass
    model.eval()
    return tokenizer, model
