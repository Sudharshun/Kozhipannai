#!/usr/bin/env python3
"""
CLI to prepare data from PDF/Word and fine-tune the domain model.

Usage:
  # 1) Put your PDF and .docx files in data/raw_docs/
  # 2) Prepare dataset (ingest + chunk + instruction format)
  python scripts/run_train.py prepare

  # 3) Train (will prepare data if not already done)
  python scripts/run_train.py train

  # 4) Train skipping data prep (reuse existing data/processed/)
  python scripts/run_train.py train --skip-data-prep
"""
import argparse
import sys
from pathlib import Path

# Allow importing from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train import load_config, train
from src.prepare_dataset import build_dataset


def cmd_prepare(args):
    config = load_config(args.config)
    data_cfg = config["data"]
    raw = args.raw_docs or data_cfg["raw_docs_dir"]
    build_dataset(
        raw_docs_dir=raw,
        processed_dir=data_cfg["processed_dir"],
        chunk_size=data_cfg["chunk_size"],
        chunk_overlap=data_cfg["chunk_overlap"],
        format=data_cfg.get("format", "instruction"),
    )
    print("Dataset saved to", data_cfg["processed_dir"], "/ train_data")


def cmd_train(args):
    train(
        config_path=args.config,
        raw_docs_dir=args.raw_docs,
        skip_data_prep=args.skip_data_prep,
    )
    print("Model saved to output/domain_model (or path in config)")


def _default_config():
    """Use Mac-optimized config on macOS (M3 etc.) when the default is requested."""
    import platform
    if platform.system() == "Darwin":
        from pathlib import Path
        mac_cfg = Path(__file__).resolve().parent.parent / "config.mac.yaml"
        if mac_cfg.exists():
            return str(mac_cfg)
    return "config.yaml"


def main():
    parser = argparse.ArgumentParser(description="Domain LLM fine-tuning from PDF/Word")
    sub = parser.add_subparsers(dest="command", required=True)
    # prepare
    p_prepare = sub.add_parser("prepare", help="Ingest docs and build dataset only")
    p_prepare.add_argument("--config", default=None, help="Config file (default: config.mac.yaml on Mac, else config.yaml)")
    p_prepare.add_argument("--raw-docs", default=None, help="Directory with PDF/Word files")
    p_prepare.set_defaults(func=cmd_prepare)
    # train
    p_train = sub.add_parser("train", help="Prepare (if needed) and run training")
    p_train.add_argument("--config", default=None, help="Config file (default: config.mac.yaml on Mac, else config.yaml)")
    p_train.add_argument("--raw-docs", default=None)
    p_train.add_argument("--skip-data-prep", action="store_true", help="Use existing processed data")
    p_train.set_defaults(func=cmd_train)

    args = parser.parse_args()
    if args.config is None:
        args.config = _default_config()
    args.func(args)


if __name__ == "__main__":
    main()
