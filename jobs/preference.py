"""Continue a completed register SFT adapter with reference-anchored DPO on training documents."""

import gc
import hashlib
import json
import logging
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from preferences import build_preferences
from train import generate, load_model, local, merge, parse_args, read_jsonl, write_jsonl
from transformers import AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main() -> None:
    """Copy the frozen SFT adapter as DPO reference; optimize a second copy and merge its final weights."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    data, out = local(args.data), local(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parent = Path("/work/parent")
    records = build_preferences(read_jsonl(data / "train_examples.jsonl"))
    if not records:
        raise ValueError("no training-only preference pairs")
    write_jsonl(out / "preferences.jsonl", records)
    provenance = {
        "parent_run": (parent / "run.txt").read_text().strip(),
        "train_examples_sha256": hashlib.sha256((data / "train_examples.jsonl").read_bytes()).hexdigest(),
        "parent_adapter_sha256": hashlib.sha256((parent / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "preferences_sha256": hashlib.sha256((out / "preferences.jsonl").read_bytes()).hexdigest(),
        "reference": "frozen copy of the parent SFT adapter",
        "beta": 0.1,
        "losses": {"sigmoid": 1.0, "sft": 0.1},
        "count": len(records),
    }
    (out / "preference_provenance.json").write_text(json.dumps(provenance, indent=2))
    logging.info("DPO provenance: %s; GPU: %s", provenance, torch.cuda.get_device_name(0))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = load_model(args.model)
    base.requires_grad_(False)
    base.config.use_cache = False
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(base, parent, is_trainable=True, low_cpu_mem_usage=True)
    rows = [
        {
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "chosen": [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}],
        }
        for r in records
    ]
    trainer = DPOTrainer(
        model=model,
        args=DPOConfig(
            output_dir="/work/dpo-trainer",
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            beta=0.1,
            loss_type=["sigmoid", "sft"],
            loss_weights=[1.0, 0.1],
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            precompute_ref_log_probs=True,
            precompute_ref_batch_size=1,
            bf16=True,
            optim="adamw_8bit",
            max_length=2048,
            warmup_steps=2,
            lr_scheduler_type="cosine",
            logging_steps=1,
            eval_strategy="no",
            save_strategy="no",
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
    )
    if "ref" not in model.peft_config:
        raise RuntimeError("DPO did not install its frozen copy of the SFT adapter")
    trainer.train()
    model.save_pretrained(out / "adapter", selected_adapters=["default"])
    (out / "metrics.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    del trainer
    model.gradient_checkpointing_disable()
    write_jsonl(out / "probes.jsonl", generate(model, tokenizer, read_jsonl(data / "probe_examples.jsonl"), args))
    write_jsonl(out / "finetuned.jsonl", generate(model, tokenizer, read_jsonl(data / "test_examples.jsonl"), args))
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    merge(args.model, out)
    (out / "DONE").write_text(json.dumps({**vars(args), **provenance}))


if __name__ == "__main__":
    main()
