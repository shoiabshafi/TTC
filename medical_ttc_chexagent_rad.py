import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    GenerationConfig,
)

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


def perturb_image(image: Image.Image, kind: str, strength: float) -> Image.Image:
    from PIL import ImageEnhance, ImageFilter
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(strength)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(strength)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=strength))
    return image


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


class CheXagentTTS:
    """PRC-TTS pipeline using CheXagent-8b instead of Qwen."""

    def __init__(self, model_id: str = "StanfordAIMI/CheXagent-8b", gpu: str = "cuda:0"):
        self.device = gpu if torch.cuda.is_available() else "cpu"
        # Must match Mistral backbone's internal bfloat16 weights
        self.dtype = torch.bfloat16

        print(f"Loading CheXagent-8b on {self.device} ...")
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # Don't use CheXagent's default generation_config (num_beams=5 causes dtype issues)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            trust_remote_code=True,
        ).to(self.device).eval()

        # NLI verifier (runs on CPU)
        self.nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID).to("cpu").eval()
        labels = {v.lower(): k for k, v in self.nli_model.config.id2label.items()}
        self.entail_idx = labels.get("entailment", 2)

    # ─── core generate ────────────────────────────────────────────
    def _generate(self, image: Image.Image, prompt: str, temperature: float = 0.0, max_new_tokens: int = 64) -> Tuple[str, int]:
        """Single CheXagent generation call.
        Prompt format:  ' USER: <s>{prompt} ASSISTANT: <s>'
        """
        text_input = f" USER: <s>{prompt} ASSISTANT: <s>"
        inputs = self.processor(
            images=[image],
            text=text_input,
            return_tensors="pt",
        ).to(device=self.device, dtype=self.dtype)

        gen_cfg = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            num_beams=1,  # greedy/sampling – avoid beam search dtype issues
        )
        if temperature > 0:
            gen_cfg["temperature"] = temperature
            gen_cfg["top_p"] = 0.9

        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_cfg)

        # Decode only newly generated tokens
        # CheXagent returns the full sequence; decode and strip the prompt echo
        response = self.processor.tokenizer.decode(out[0], skip_special_tokens=True)
        # The model often echoes the prompt; try to grab only the ASSISTANT part
        if "ASSISTANT:" in response:
            response = response.split("ASSISTANT:")[-1].strip()
        gen_token_count = max(1, out.shape[1] - inputs["input_ids"].shape[1]) if "input_ids" in inputs else len(out[0])
        return response, int(gen_token_count)

    # ─── Stage 1: Perception ──────────────────────────────────────
    def perception(self, image: Image.Image, question: str, p: int = 4) -> Tuple[List[str], int]:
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

    # ─── Stage 2: Reasoning ───────────────────────────────────────
    def reasoning(self, image: Image.Image, question: str, desc: str) -> Tuple[str, int]:
        prompt = (
            f"Given this medical image and the observation that {desc}, answer this question in exactly one word.\n"
            f"Question: {question}\n"
            "Final Answer:"
        )
        txt, toks = self._generate(image, prompt, temperature=0.0, max_new_tokens=16)
        return canon(txt), toks

    # ─── NLI verifier ─────────────────────────────────────────────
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

    # ─── Full PRC-TTS pipeline ────────────────────────────────────
    def prc_tts(self, image: Image.Image, question: str, p: int = 4) -> Tuple[str, int, int, List[str], List[str]]:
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


# ─── Dataset loader ──────────────────────────────────────────────
def load_vqarad_test() -> List[dict]:
    """Load VQA-RAD test split from HuggingFace, filter to yes/no."""
    ds = load_dataset("flaviagiammarino/vqa-rad", split="test")
    out = []
    for i, ex in enumerate(ds):
        ans = str(ex["answer"])
        if canon(ans) in {"yes", "no"}:
            out.append({
                "idx": i,
                "image": ex["image"].convert("RGB"),
                "question": ex["question"],
                "answer": ans,
            })
    print(f"VQA-RAD test: {len(out)} closed-ended (yes/no) samples")
    return out


# ─── Main ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_csv", default="/home/p24cs0004/TTC_new_codex/prc_tts_chexagent_rad.csv")
    parser.add_argument("--n", type=int, default=4, help="Number of perception samples (p)")
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model_id", default="StanfordAIMI/CheXagent-8b")
    parser.add_argument("--sample_temp", type=float, default=0.8)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    runner = CheXagentTTS(args.model_id, gpu="cuda:0")
    data = load_vqarad_test()
    if args.max_samples is not None:
        data = data[: args.max_samples]

    rows = []
    correct = 0
    for ex in tqdm(data, desc="PRC-TTS/CheXagent/VQA-RAD"):
        image = ex["image"]
        q = ex["question"]
        gt = ex["answer"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        st = time.time()
        pred, calls, toks, descs, answers = runner.prc_tts(image, q, p=args.n)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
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
        "model": args.model_id,
        "dataset": "VQA-RAD (yes/no)",
        "n": len(rows),
        "accuracy": correct / max(1, len(rows)),
        "avg_calls": sum(r.calls for r in rows) / max(1, len(rows)),
        "avg_tokens": sum(r.gen_tokens for r in rows) / max(1, len(rows)),
        "avg_sec": sum(r.sec for r in rows) / max(1, len(rows)),
        "out_csv": args.out_csv,
    }, indent=2))


if __name__ == "__main__":
    main()
