import argparse, json, torch
from datasets import load_from_disk
from transformers import Qwen2VLForConditionalGeneration
from peft import PeftModel
from common import MODEL_ID, PROMPT_COL, load_processor, build_messages

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_prepared")
    ap.add_argument("--variant", choices=list(PROMPT_COL), required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    processor = load_processor()
    processor.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    ds = load_from_disk(args.data)["test"]
    if args.limit:
        ds = ds.select(range(args.limit))
    col = PROMPT_COL[args.variant]
    with open(args.out, "w") as fh:
        for i in range(0, len(ds), args.bs):
            b = ds[i:i + args.bs]
            texts = [processor.apply_chat_template(
                build_messages(p), tokenize=False, add_generation_prompt=True)
                for p in b[col]]
            enc = processor(text=texts, images=[im.convert("RGB") for im in b["image"]],
                            padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                     do_sample=False)
            gen = processor.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
            for rid, tgt, pred in zip(b["id"], b["target"], gen):
                fh.write(json.dumps({"id": rid, "target": tgt,
                                     "prediction": pred.strip()}) + "\n")
            print(f"{min(i + args.bs, len(ds))}/{len(ds)}", flush=True)
