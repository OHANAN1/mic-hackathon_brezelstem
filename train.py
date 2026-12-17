import argparse, math
import numpy as np
import torch
from datasets import load_from_disk
from transformers import (Qwen2VLForConditionalGeneration, Trainer,
                          TrainingArguments, set_seed)
from peft import LoraConfig, get_peft_model
from common import MODEL_ID, PROMPT_COL, load_processor, build_messages


class Collator:
    def __init__(self, processor, col):
        self.p, self.col = processor, col
        self.marker = processor.tokenizer.encode("<|im_start|>assistant",
                                                 add_special_tokens=False)

    def __call__(self, batch):
        texts = [self.p.apply_chat_template(
            build_messages(ex[self.col], ex["target"]), tokenize=False) for ex in batch]
        images = [ex["image"].convert("RGB") for ex in batch]
        enc = self.p(text=texts, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        n = len(self.marker)
        for i, ids in enumerate(enc["input_ids"].tolist()):
            start = max(j for j in range(len(ids) - n + 1) if ids[j:j + n] == self.marker)
            labels[i, :start + n + 1] = -100  # loss only on the answer (+1 = newline)
        enc["labels"] = labels
        return dict(enc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_final")
    ap.add_argument("--variant", choices=list(PROMPT_COL), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=-1)
    args = ap.parse_args()
    set_seed(args.seed)

    processor = load_processor()
    processor.tokenizer.padding_side = "right"
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    train = load_from_disk(args.data)["train"]
    collator = Collator(processor, PROMPT_COL[args.variant])

    # Pre-flight: forward+backward on the longest samples, so an OOM shows up now.
    lens = [len(t) for t in train["target"]]
    worst = [train[int(i)] for i in np.argsort(lens)[-args.bs:]]
    dev = next(model.parameters()).device
    batch = {k: v.to(dev) for k, v in collator(worst).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss
    loss.backward()
    print(f"[preflight] longest batch: {batch['input_ids'].shape[1]} tokens, "
          f"loss={loss.item():.3f}, "
          f"peak memory={torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    model.zero_grad(set_to_none=True)
    del batch, loss
    torch.cuda.empty_cache()

    steps_per_epoch = math.ceil(len(train) / (args.bs * args.accum))
    total_steps = (args.max_steps if args.max_steps > 0
                   else math.ceil(steps_per_epoch * args.epochs))
    trainer = Trainer(
        model=model, train_dataset=train, data_collator=collator,
        args=TrainingArguments(
            output_dir=args.out, seed=args.seed, num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.accum,
            learning_rate=args.lr, lr_scheduler_type="cosine",
            warmup_steps=max(1, int(0.03 * total_steps)),
            bf16=True, logging_steps=20, save_strategy="no", report_to="none",
            remove_unused_columns=False, dataloader_num_workers=4))
    trainer.train()
    model.save_pretrained(args.out)
