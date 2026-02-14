"""
Build a HuggingFace Dataset from ingested chunks for instruction fine-tuning.
Matches the Open-Insurance-LLM chat format: System / User / Assistant.
"""
from pathlib import Path

from datasets import Dataset

from .ingest_docs import ingest_directory


# Align with model's chat template: System, User, Assistant
SYSTEM_PROMPT = (
    "You are a helpful assistant with expertise in the provided domain. "
    "Answer based only on the given context. If the answer is not in the context, say so."
)


def chunk_to_instruction(chunk: str, format: str = "instruction") -> dict:
    """
    Turn a text chunk into an instruction-style example.
    format "instruction": wrap as context + question + answer (model learns to use the doc).
    format "completion": raw chunk as continuation (simpler, good for pure knowledge injection).
    """
    if format == "completion":
        return {"text": chunk}

    # Instruction: we ask "what does this document say?" and answer with the chunk
    user_msg = (
        "Based on the following context, summarize the key information "
        "and be ready to answer questions about it.\n\nContext:\n" + chunk
    )
    assistant_msg = (
        "I have read and understood the context. The document covers the topics and details above. "
        "Ask me any specific question about this content."
    )
    return {
        "system": SYSTEM_PROMPT,
        "user": user_msg,
        "assistant": assistant_msg,
    }


def build_dataset(
    raw_docs_dir: str | Path,
    processed_dir: str | Path,
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
    format: str = "instruction",
) -> Dataset:
    """
    Ingest docs from raw_docs_dir, convert to instruction format, and return a Dataset.
    Optionally save to processed_dir as JSON/parquet for reuse.
    """
    chunks = ingest_directory(raw_docs_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise FileNotFoundError(
            f"No PDF or Word files found in {raw_docs_dir}. "
            "Add .pdf or .docx files and run again."
        )

    if format == "completion":
        rows = [{"text": c["text"]} for c in chunks]
    else:
        rows = []
        for c in chunks:
            ex = chunk_to_instruction(c["text"], format=format)
            # Single string for causal LM: concatenate system/user/assistant like the chat template
            text = (
                f"System: {ex['system']}\n\nUser: {ex['user']}\n\nAssistant: {ex['assistant']}"
            )
            rows.append({"text": text})

    dataset = Dataset.from_list(rows)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(processed_dir / "train_data"))
    return dataset
