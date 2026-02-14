#!/usr/bin/env python3
"""
Merge the LoRA adapter in output/domain_model with a base model and save a single
full model. The test_rig can then load only from that folder (no Hugging Face).

Usage:
  # If you have the base model already (e.g. downloaded to output/base_model):
  python scripts/merge_adapter.py --adapter output/domain_model --base output/base_model --output output/domain_model_merged

  # Or use Hugging Face base once (downloads, merges, saves locally):
  python scripts/merge_adapter.py --adapter output/domain_model --output output/domain_model_merged

Then in the test_rig set Model path to: output/domain_model_merged
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def is_full_model(path: Path) -> bool:
    """True if path contains a full transformers model (config + weights)."""
    if not (path / "config.json").exists():
        return False
    # Has weight file(s)
    if (path / "model.safetensors").exists():
        return True
    if (path / "pytorch_model.bin").exists():
        return True
    if list(path.glob("model-*.safetensors")):
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter with base model and save full model")
    parser.add_argument("--adapter", default="output/domain_model", help="Path to adapter (output/domain_model)")
    parser.add_argument("--base", default=None, help="Path to base model folder, or Hugging Face model id")
    parser.add_argument("--output", default="output/domain_model_merged", help="Where to save the merged model")
    args = parser.parse_args()

    adapter_path = Path(args.adapter)
    if not (adapter_path / "adapter_config.json").exists():
        raise SystemExit(f"Adapter path must contain adapter_config.json: {adapter_path}")

    with open(adapter_path / "adapter_config.json") as f:
        adapter_config = json.load(f)
    default_base = adapter_config.get("base_model_name_or_path", "")

    base_path_or_id = args.base or default_base
    if not base_path_or_id:
        raise SystemExit("Set --base to a local folder (e.g. output/base_model) or a Hugging Face model id")

    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)

    print("Loading base model from", base_path_or_id)
    dtype = torch.float16  # keep smaller for saving
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_path_or_id),
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    print("Loading adapter from", adapter_path)
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model = model.merge_and_unload()
    model.eval()

    print("Saving merged model to", out_path)
    model.save_pretrained(out_path, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), trust_remote_code=True)
    tokenizer.save_pretrained(out_path)
    print("Done. Use in test_rig: Model path =", out_path)


if __name__ == "__main__":
    main()
