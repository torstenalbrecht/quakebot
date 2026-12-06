"""LoRA-Fine-Tuning eines kleinen Instruct-Modells auf die Quake-Taktik.

Braucht eine GPU (Qwen2.5-1.5B: ~8 GB VRAM reichen, 3B: ~16 GB).
  pip install "torch" "transformers>=4.45" "trl>=0.12" "peft>=0.13" "datasets" "accelerate"

  python training/finetune.py --data sft.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --out quake-tactics
  python training/finetune.py --dpo dpo.jsonl --base quake-tactics/merged --out quake-tactics-dpo   # optional

Danach nach GGUF konvertieren und in Ollama laden (siehe training/README.md).
"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="SFT-Datei aus build_dataset.py")
    ap.add_argument("--dpo", help="DPO-Paare aus build_dataset.py --dpo")
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="quake-tactics")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="auto")
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    if args.dpo:
        from trl import DPOConfig, DPOTrainer
        ds = load_dataset("json", data_files=args.dpo, split="train")
        cfg = DPOConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr / 10,
                        per_device_train_batch_size=4, gradient_accumulation_steps=4, beta=0.1,
                        bf16=True, logging_steps=10, save_strategy="epoch", report_to=[])
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    else:
        from trl import SFTConfig, SFTTrainer
        ds = load_dataset("json", data_files=args.data, split="train").train_test_split(test_size=0.05, seed=0)
        cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
                        per_device_train_batch_size=8, gradient_accumulation_steps=2, max_length=1536,
                        assistant_only_loss=True, bf16=True, logging_steps=10, eval_strategy="epoch",
                        save_strategy="epoch", report_to=[])
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["test"],
                             processing_class=tok, peft_config=lora)
    trainer.train()

    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{args.out}/merged")
    tok.save_pretrained(f"{args.out}/merged")
    print(f"Fertig: {args.out}/merged  -> jetzt nach GGUF konvertieren (training/README.md)")


if __name__ == "__main__":
    main()
