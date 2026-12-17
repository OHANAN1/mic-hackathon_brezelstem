import re
from transformers import AutoProcessor

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
PROMPT_COL = {"base": "prompt_base", "ext": "prompt_ext", "shuf": "prompt_shuf"}


def load_processor():
    # 256-400 image tokens; must be identical for training and inference
    return AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=400 * 28 * 28)


def build_messages(prompt, target=None):
    msgs = [{"role": "user",
             "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if target is not None:
        msgs.append({"role": "assistant",
                     "content": [{"type": "text", "text": target}]})
    return msgs


NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)"
TRIPLE = re.compile(rf"^\s*({NUM})\s+({NUM})\s+({NUM})\s*$")
ATOM = re.compile(rf"^\s*([A-Z][a-z]?)\s+({NUM})\s+({NUM})\s+({NUM})(?=\.?(?:\s|$))")


def parse_structure(text):
    """Parse AtomGPT-style text: 'a b c' / 'alpha beta gamma' / 'El x y z' lines."""
    if not text:
        return None
    lines = text.strip().splitlines()
    for i in range(len(lines) - 1):
        m1, m2 = TRIPLE.match(lines[i]), TRIPLE.match(lines[i + 1])
        if not (m1 and m2):
            continue
        els, frac = [], []
        for ln in lines[i + 2:]:
            m = ATOM.match(ln)
            if not m:
                if els:
                    break
                continue
            els.append(m.group(1))
            frac.append([float(m.group(k)) for k in (2, 3, 4)])
        if els:
            return {"lengths": [float(x) for x in m1.groups()],
                    "angles": [float(x) for x in m2.groups()],
                    "elements": els, "frac": frac}
    return None


def parse_miller(text):
    m = re.search(r"miller[^0-9-]*(-?\d)\s*,?\s*(-?\d)\s*,?\s*(-?\d)", text or "", re.I)
    return tuple(int(x) for x in m.groups()) if m else None
