"""
Streamlit chatbot that uses the fine-tuned domain model (output/domain_model).
Run from project root: streamlit run test_rig/app.py
"""
from pathlib import Path

import streamlit as st
import torch

# Resolve model path: prefer merged model (no HF), else adapter folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MERGED = PROJECT_ROOT / "output" / "domain_model_merged"
_ADAPTER = PROJECT_ROOT / "output" / "domain_model"
DEFAULT_MODEL_PATH = _MERGED if _MERGED.exists() and (_MERGED / "config.json").exists() else _ADAPTER

SYSTEM_PROMPT = (
    "You are a helpful assistant with expertise in the provided domain. "
    "Answer based on your training. If you are unsure, say so."
)


def _ensure_deps():
    """Ensure we're running with the project venv (peft, transformers)."""
    try:
        from peft import PeftModel  # noqa: F401
    except ImportError:
        import sys
        venv = getattr(sys, "base_prefix", sys.prefix)
        st.error(
            "**Missing `peft`** — Streamlit is using a different Python than your project venv.\n\n"
            "Run the app with the **project venv** so all deps are available:\n\n"
            "```bash\n"
            "cd Kozhipannai\n"
            ".venv/bin/python -m streamlit run test_rig/app.py\n"
            "```\n\n"
            "Or from project root: `./test_rig/run.sh`"
        )
        st.stop()


def _is_full_model(path: Path) -> bool:
    """True if path contains a full transformers model (config + weights)."""
    if not (path / "config.json").exists():
        return False
    if (path / "model.safetensors").exists():
        return True
    if (path / "pytorch_model.bin").exists():
        return True
    if list(path.glob("model-*.safetensors")):
        return True
    return False


@st.cache_resource
def load_model_and_tokenizer(model_path: str, base_model_path: str | None = None):
    """Load the model and tokenizer from local paths only (no Hugging Face).
    - If model_path is a full merged model, load it directly.
    - If model_path is an adapter, base_model_path must point to a local base model folder.
    """
    _ensure_deps()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model path not found: {path}")

    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    import platform
    if platform.system() == "Darwin":
        device_map = "cpu"
        dtype = torch.float16
    elif torch.cuda.is_available():
        device_map = "auto"
        dtype = torch.bfloat16
    else:
        device_map = "cpu"
        dtype = torch.float16

    if _is_full_model(path):
        # Single folder: merged model (e.g. output/domain_model_merged)
        model = AutoModelForCausalLM.from_pretrained(
            str(path),
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        model.eval()
        return model, tokenizer

    # Adapter-only: need local base model
    base_path = None
    if base_model_path and Path(base_model_path).exists():
        base_path = Path(base_model_path)
    else:
        base_path_file = path / "base_model_path.txt"
        if base_path_file.exists():
            base_path = Path(base_path_file.read_text().strip())
            if not base_path.is_absolute():
                base_path = (path.parent / base_path).resolve()
            if not base_path.exists():
                base_path = None
    if not base_path or not base_path.exists():
        raise FileNotFoundError(
            "This folder is a PEFT adapter, not a full model. Either:\n"
            "1. Run the merge script and use the merged model: "
            "`python scripts/merge_adapter.py --output output/domain_model_merged`, then set Model path to output/domain_model_merged\n"
            "2. Or set **Base model path** in the sidebar to a local folder containing the base model (e.g. output/base_model)"
        )
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, str(path))
    model.eval()
    return model, tokenizer


def build_prompt(messages: list[dict]) -> str:
    """Format chat history as System / User / Assistant text for the model."""
    parts = []
    for m in messages:
        role = m["role"]
        content = m["content"].strip()
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 512, **kwargs):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=kwargs.get("do_sample", False),
            temperature=kwargs.get("temperature", 0.7),
            top_p=kwargs.get("top_p", 1.0),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return reply


def main():
    st.set_page_config(page_title="Domain Chat", page_icon="💬", layout="centered")
    _ensure_deps()
    st.title("Domain model chatbot")
    st.caption("Uses the fine-tuned model from `output/domain_model` (local only, no Hugging Face)")

    model_path = st.sidebar.text_input(
        "Model path",
        value=str(DEFAULT_MODEL_PATH),
        help="Path to merged model (e.g. output/domain_model_merged) or adapter folder.",
    )
    base_model_path = st.sidebar.text_input(
        "Base model path (only for adapter)",
        value="",
        help="If Model path is an adapter, set this to a local base model folder (e.g. output/base_model). Leave empty when using a merged model.",
    )

    max_new_tokens = st.sidebar.slider("Max new tokens", 128, 1024, 512)
    do_sample = st.sidebar.checkbox("Sample (non-greedy)", value=True)
    temperature = st.sidebar.slider("Temperature", 0.1, 1.0, 0.7) if do_sample else 0.0
    top_p = st.sidebar.slider("Top p", 0.0, 1.0, 1.0) if do_sample else 1.0

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for msg in st.session_state.messages:
        if msg["role"] == "system":
            continue
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask something..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    model, tokenizer = load_model_and_tokenizer(model_path, base_model_path or None)
                    full_prompt = build_prompt(st.session_state.messages)
                    reply = generate(
                        model, tokenizer, full_prompt,
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                except FileNotFoundError as e:
                    st.error(str(e))
                    st.info("Train the model first: `python scripts/run_train.py train`")
                except Exception as e:
                    st.exception(e)

    if st.sidebar.button("Clear chat"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()


if __name__ == "__main__":
    main()
