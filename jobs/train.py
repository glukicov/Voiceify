"""GPU job for one model: base generations, QLoRA SFT, fine-tuned generations, merged weights.

Runs on one L4 (see ``vm_startup.sh``). A ``gs://`` path maps to ``/gcs/...`` for a Vertex-style FUSE mount; the VM
passes local paths instead. Generating with the base model *before* training gives the eval its baseline from
the same weights, prompts and sampling settings, so the only difference between the two outputs is the fine-tune.
"""

import argparse
import gc
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

log = logging.getLogger("train")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NON_TEXT_MODULES = r".*(vision|audio).*"
SERVING_FILES = ["*.json", "*.jinja", "*.model", "*.txt"]


def local(path: str) -> Path:
    """Map ``gs://bucket/x`` to the ``/gcs/bucket/x`` FUSE mount Vertex provides."""
    return Path("/gcs") / path.removeprefix("gs://") if path.startswith("gs://") else Path(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write one JSON object per line, keeping emoji as-is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def load_model(model_id: str) -> Any:
    """Load the full (multimodal) checkpoint in 4-bit; only text is ever fed to it."""
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, quantization_config=quantization, device_map={"": 0}
    )


@torch.inference_mode()
def generate(model: Any, tokenizer: Any, examples: list[dict[str, Any]], args: argparse.Namespace) -> list[dict]:
    """Sample one rewrite per test prompt, in left-padded batches."""
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    rows = []
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start : start + args.batch_size]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": example["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for example in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        torch.manual_seed(args.seed + start)
        began = time.monotonic()
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
        for example, tokens in zip(batch, new_tokens, strict=True):
            rows.append({"id": example["id"], "output": tokenizer.decode(tokens, skip_special_tokens=True).strip()})
        log.info("Generated %d/%d in %.0fs", len(rows), len(examples), time.monotonic() - began)
    return rows


def to_prompt_completion(record: dict[str, Any]) -> dict[str, Any]:
    """Prompt-completion format, so TRL computes the loss on the author's text only, never on the prompt."""
    user, assistant = record["messages"]
    return {"prompt": [user], "completion": [assistant]}


def train(model: Any, tokenizer: Any, data: Path, out: Path, args: argparse.Namespace) -> Any:
    """QLoRA SFT on the train split, evaluating loss on the held-out test documents each epoch."""
    train_rows = read_jsonl(data / "train.jsonl")[: args.limit or None]
    test_rows = read_jsonl(data / "test.jsonl")[: args.limit or None]
    tokenizer.padding_side = "right"
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=tempfile.mkdtemp(),
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=4,
            gradient_checkpointing=True,
            bf16=True,
            optim="adamw_8bit",
            lr_scheduler_type="cosine",
            warmup_steps=5,
            weight_decay=0.01,
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="no",
            report_to="none",
            max_length=2048,
            packing=False,
            completion_only_loss=True,
            seed=args.seed,
        ),
        train_dataset=Dataset.from_list([to_prompt_completion(row) for row in train_rows]),
        eval_dataset=Dataset.from_list([to_prompt_completion(row) for row in test_rows]),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=args.rank,
            lora_alpha=args.rank * 2,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            exclude_modules=NON_TEXT_MODULES,
            task_type="CAUSAL_LM",
        ),
    )
    trainer.train()
    trainer.save_model(str(out / "adapter"))
    (out / "metrics.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    return trainer.model


def merge(model_id: str, out: Path) -> None:
    """Merge the adapter into a bf16 copy of the base on CPU (a 4-bit base cannot be merged cleanly).

    The serving files that ``save_pretrained`` does not write (processor and chat template configs) are copied
    from the base checkpoint, so vLLM can load the merged folder exactly as it would the original. Only files
    matching ``SERVING_FILES`` are copied: the cached snapshot folder also holds the base weights, and copying
    those would put the untuned model next to the tuned one.
    """
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(out / "adapter")).merge_and_unload()
    staging = Path(tempfile.mkdtemp())
    merged.save_pretrained(str(staging), max_shard_size="2GB")
    source = Path(snapshot_download(model_id, allow_patterns=SERVING_FILES))
    for pattern in SERVING_FILES:
        for file in source.glob(pattern):
            if not (staging / file.name).exists():
                shutil.copy(file, staging / file.name)
    shutil.copytree(staging, out / "merged", dirs_exist_ok=True)
    log.info("Merged model written to %s", out / "merged")


def parse_args() -> argparse.Namespace:
    """Hyperparameters default to a small-data QLoRA recipe; ``--limit`` makes a cheap smoke run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=9)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    """Baseline, train, compare, merge: in that order, so a crash late still leaves the generations."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    data, out = local(args.data), local(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log.info("Arguments: %s; GPU: %s", vars(args), torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    examples = read_jsonl(data / "test_examples.jsonl")[: args.limit or None]
    model = load_model(args.model)

    write_jsonl(out / "base.jsonl", generate(model, tokenizer, examples, args))
    model = train(model, tokenizer, data, out, args)
    write_jsonl(out / "finetuned.jsonl", generate(model, tokenizer, examples, args))

    probes = data / "probe_examples.jsonl"
    if probes.exists() and not args.limit:
        write_jsonl(out / "probes.jsonl", generate(model, tokenizer, read_jsonl(probes), args))

    if args.merge:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        merge(args.model, out)
    (out / "DONE").write_text(json.dumps(vars(args)))


if __name__ == "__main__":
    main()
