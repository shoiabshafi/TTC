import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoModelForSequenceClassification
from qwen_vl_utils import process_vision_info


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
NLI_THRESH = 0.5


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


def perturb_image(image: Image.Image, kind: str, strength: float) -> Image.Image:
    from PIL import ImageEnhance, ImageFilter
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(strength)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(strength)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=strength))
    return image


def build_messages(image, text):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


@dataclass
class Row:
    idx: int
    question: str
    gt: str
    pred: str
    correct: bool
    calls: int
    gen_tokens: int
    sec: float
    stage1_descs: str
    stage2_answers: str


class QwenTTS:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", gpu: str = "cuda:0"):
        self.device = gpu if torch.cuda.is_available() else "cpu"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map={"": 0} if torch.cuda.is_available() else None,
            trust_remote_code=True,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID).to("cpu").eval()
        labels = {v.lower(): k for k, v in self.nli_model.config.id2label.items()}
        self.entail_idx = labels.get("entailment", 2)

    def _generate(self, image, prompt: str, temperature: float = 0.0, max_new_tokens: int = 64) -> Tuple[str, int]:
        messages = build_messages(image, prompt)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to(self.device)
        in_len = inputs.input_ids.shape[1]
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0)
        if temperature > 0:
            gen_cfg["temperature"] = temperature
            gen_cfg["top_p"] = 0.9
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_cfg)
        txt = self.processor.batch_decode(out[:, in_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return txt, int(out.shape[1] - in_len)

    def perception(self, image, question: str, p: int = 4) -> Tuple[List[str], int]:
        prompt = (
            "Describe only the visual evidence in this medical image relevant to the question. "
            "Do not answer the question yet. Give a short perceptual description.\n"
            f"Question: {question}"
        )
        descs, toks = [], 0
        for _ in range(p):
            txt, t = self._generate(image, prompt, temperature=0.8, max_new_tokens=48)
            descs.append(canon(txt))
            toks += t
        return descs, toks

    def reasoning(self, image, question: str, desc: str) -> Tuple[str, int]:
        prompt = (
            f"Given this medical image and the observation that {desc}, answer this question in exactly one word.\n"
            f"Question: {question}\n"
            "Final Answer:"
        )
        txt, toks = self._generate(image, prompt, temperature=0.0, max_new_tokens=16)
        return canon(txt), toks

    @torch.inference_mode()
    def _entail_prob(self, premise: str, hypothesis: str) -> float:
        enc = self.nli_tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
        logits = self.nli_model(**enc).logits[0]
        return float(torch.softmax(logits, dim=-1)[self.entail_idx].item())

    def verifier_score(self, question: str, desc: str, ans: str) -> float:
        """
        MVV-like score:
        - entailment(desc -> answer explanation)
        - entailment(answer -> short canonicalized claim)
        """
        if not ans:
            return 0.0
        answer_claim = f"The answer is {canon(ans)}."
        s1 = self._entail_prob(desc, answer_claim)
        s2 = self._entail_prob(question, answer_claim)
        binary_bonus = 0.1 if canon(ans) in {"yes", "no"} else 0.0
        return max(0.0, min(1.0, 0.5 * s1 + 0.5 * s2 + binary_bonus))

    def prc_tts(self, image, question: str, p: int = 4) -> Tuple[str, int, int, List[str], List[str]]:
        descs, toks1 = self.perception(image, question, p=p)
        answers = []
        toks2 = 0
        weights = []
        for d in descs:
            a, t = self.reasoning(image, question, d)
            answers.append(a)
            toks2 += t
            weights.append(self.verifier_score(question, d, a))
        if not answers:
            return "", 1, toks1 + toks2, descs, answers
        weighted = {}
        for a, w in zip(answers, weights):
            weighted[a] = weighted.get(a, 0.0) + w
        final = max(weighted.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        return final, 1 + p, toks1 + toks2, descs, answers


def load_slake_test(root: str) -> List[dict]:
    root = Path(root)
    paths = [root / "test.json", root / "Slake1.0" / "test.json", root / "SLAKE" / "test.json"]
    for p in paths:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            out = []
            for i, ex in enumerate(data):
                if ex.get("q_lang", "en") != "en":
                    continue
                img_name = ex.get("img_name") or ex.get("image") or ex.get("image_name")
                img_path = None
                candidates = [
                    root / "imgs" / img_name,
                    root / "Slake1.0" / "imgs" / img_name,
                    root / "SLAKE" / "imgs" / img_name,
                    root / img_name,
                ]
                for c in candidates:
                    if c.exists():
                        img_path = str(c)
                        break
                if img_path:
                    ans = str(ex["answer"])
                    if canon(ans) in {"yes", "no"}:
                        out.append({"idx": i, "image": img_path, "question": ex["question"], "answer": ans})
            return out
    raise FileNotFoundError("Could not find SLAKE test.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/p24cs0004/TTC")
    parser.add_argument("--out_csv", default="/home/p24cs0004/TTC_new_codex/prc_tts_slake.csv")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--gpu", default="cuda:3")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--sample_temp", type=float, default=0.8)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    runner = QwenTTS(args.model_id, gpu="cuda:0")
    data = load_slake_test(args.root)
    if args.max_samples is not None:
        data = data[: args.max_samples]

    rows = []
    correct = 0
    for ex in tqdm(data, desc="PRC-TTS/SLAKE"):
        image = load_image(ex["image"])
        q = ex["question"]
        gt = ex["answer"]
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        st = time.time()
        pred, calls, toks, descs, answers = runner.prc_tts(image, q, p=args.n)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        sec = time.time() - st
        ok = exact_match(pred, gt)
        correct += int(ok)
        rows.append(Row(ex["idx"], q, gt, pred, ok, calls, toks, sec, json.dumps(descs), json.dumps(answers)))

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else [])
        if rows:
            w.writeheader()
            for r in rows:
                w.writerow(asdict(r))

    print(json.dumps({
        "n": len(rows),
        "accuracy": correct / max(1, len(rows)),
        "avg_calls": sum(r.calls for r in rows) / max(1, len(rows)),
        "avg_tokens": sum(r.gen_tokens for r in rows) / max(1, len(rows)),
        "avg_sec": sum(r.sec for r in rows) / max(1, len(rows)),
        "out_csv": args.out_csv,
    }, indent=2))


if __name__ == "__main__":
    main()
