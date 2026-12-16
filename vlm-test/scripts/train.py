import os

import torch
from common import MODEL_ID, make_messages
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

DEBUG = os.environ.get("DEBUG") == "1"

ds = load_dataset("knc6/microscopygpt-c2db-stem")
train_ds = ds["train"].select(range(32)) if DEBUG else ds["train"]

# 256x256 images -> ~ (252/28)^2 = 81 visual tokens; keep native resolution
processor = AutoProcessor.from_pretrained(
    MODEL_ID, min_pixels=224 * 224, max_pixels=280 * 280
)
processor.tokenizer.padding_side = "right"

model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(
    model,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    ),
)
model.print_trainable_parameters()


def collate_fn(examples):
    images, texts, prompt_lens = [], [], []
    for ex in examples:
        img = ex["image"].convert("RGB")  # L -> RGB
        full = processor.apply_chat_template(
            make_messages(ex["question"], ex["answer"]), tokenize=False
        )
        prompt = processor.apply_chat_template(
            make_messages(ex["question"]), tokenize=False, add_generation_prompt=True
        )
        n = processor(text=[prompt], images=[img], return_tensors="pt")[
            "input_ids"
        ].shape[1]
        images.append(img)
        texts.append(full)
        prompt_lens.append(n)

    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100  # padding
    for i, n in enumerate(prompt_lens):
        labels[i, :n] = -100  # loss only on the answer
    batch["labels"] = labels
    return batch


args = TrainingArguments(
    output_dir="checkpoints/qwen2vl-stem",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=5,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=30,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    remove_unused_columns=False,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    dataloader_num_workers=2,
    report_to="none",
)

Trainer(
    model=model, args=args, train_dataset=ds["train"], data_collator=collate_fn
).train()

model.save_pretrained("checkpoints/qwen2vl-stem/final")
processor.save_pretrained("checkpoints/qwen2vl-stem/final")
