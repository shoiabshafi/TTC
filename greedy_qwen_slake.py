import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, GenerationConfig
from qwen_vl_utils import process_vision_info


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")


def canon(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"^final answer:\s*", "", text).strip()
    text = re.split(r"[\n\.;:,\(\)\[\]]", text)[0].strip()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(".,!?\"' ")
    mapping = {"affirmative": "yes", "negative": "no", "positive": "yes", "present": "yes", "absent": "no"}
    return mapping.get(text, text)


def exact_match(pred: str, gt: str) -> bool:
    return canon(pred) == canon(gt)


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def build_messages(image, text):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def load_slake_test(root: str):
    root = Path(root)
    for p in [root / "test.json", root / "Slake1.0" / "test.json", root / "SLAKE" / "test.json"]:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            out = []
            for i, ex in enumerate(data):
                if ex.get("q_lang", "en") != "en":
                    continue
                ans = str(ex["answer"])
                if canon(ans) not in {"yes", "no"}:
                    continue
                img_name = ex.get("img_name") or ex.get("image") or ex.get("image_name")
                img_path = None
                for c in [root / "imgs" / img_name, root / "Slake1.0" / "imgs" / img_name, root / "SLAKE" / "imgs" / img_name, root / img_name]:
                    if c.exists():
                        img_path = str(c)
                        break
                if img_path:
                    out.append({"idx": i, "image": img_path, "question": ex["question"], "answer": ans})
            return out
    raise FileNotFoundError("Could not find SLAKE test.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/p24cs0004/TTC")
    parser.add_argument("--out_csv", default="/home/p24cs0004/TTC_new_codex/qwen_greedy_slake.csv")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map={"": 0} if torch.cuda.is_available() else None,
        trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)

    data = load_slake_test(args.root)
    rows = []
    correct = 0
    for ex in tqdm(data, desc="Qwen T=0 SLAKE"):
        image = load_image(ex["image"])
        q = ex["question"]
        gt = ex["answer"]
        prompt = f"Answer yes or no. If not yes/no, answer with one word.\nQuestion: {q}\nFinal Answer:"
        messages = build_messages(image, prompt)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to("cuda:0" if torch.cuda.is_available() else "cpu")
        in_len = inputs.input_ids.shape[1]
        st = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                generation_config=GenerationConfig(
                    max_new_tokens=6,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    repetition_penalty=1.0,
                ),
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pred = processor.batch_decode(out[:, in_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        pred = canon(pred)
        ok = exact_match(pred, gt)
        correct += int(ok)
        rows.append((ex["idx"], q, gt, pred, ok, time.time() - st))

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "question", "gt", "pred", "correct", "sec"])
        w.writerows(rows)

    print(json.dumps({
        "n": len(rows),
        "accuracy": correct / max(1, len(rows)),
        "avg_sec": sum(r[5] for r in rows) / max(1, len(rows)),
        "out_csv": args.out_csv,
    }, indent=2))


if __name__ == "__main__":
    main()
