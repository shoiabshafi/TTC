# Test-Time Compute for Medical VQA

This directory contains a reproducible harness for test-time compute / test-time scaling (TTC/TTS) on short-answer medical VQA.

## Goal

Evaluate whether extra inference compute improves answer accuracy on closed-ended medical VQA, while keeping the protocol clinically defensible and compute-accountable.

## Recommended benchmark setting

Use only closed-ended questions for the main paper claims. Report:

- Accuracy for yes/no and multiple-choice questions
- Tokenized F1 or exact match for short free-form answers, if the dataset protocol requires it
- Average inference cost per sample: prompts, generated tokens, runtime, and number of model calls

## Baseline-to-TTC ladder

1. `greedy`
2. `self_consistency`
3. `prompt_ensemble`
4. `visual_ensemble`
5. `verify_and_rerank`
6. `full_ttc`

The default paper claim should be `full_ttc` versus `greedy`, with ablations on the intermediate steps.

## Official numbers to cite

These are the numbers worth using as literature anchors, taken from official model reports or papers:

- MedGemma Technical Report: SLAKE tokenized F1 72.3, VQA-RAD tokenized F1 49.9 for MedGemma-4B, and 70.3 / 46.7 for the 27B text-only variant.
- MedGemma Technical Report: the report explicitly states VQA-RAD and SLAKE were evaluated with average tokenized F1 over open and closed questions, plus yes/no accuracy.
- OpenMed Qwen2.5-3B-MedVL model card: base Qwen2.5-VL-3B-Instruct exact match 0.5033 on VQA-RAD and 0.5438 on SLAKE; fine-tuned 0.5211 and 0.6032.
- TinyLLaVA-Med paper: closed-ended accuracy 64.54 on VQA-RAD and 70.70 on SLAKE.

Links:

- [MedGemma Technical Report](https://arxiv.org/abs/2507.05201)
- [OpenMed Qwen2.5-3B-MedVL model card](https://huggingface.co/OpenMed/Qwen2.5-3B-MedVL)
- [TinyLLaVA-Med paper](https://arxiv.org/abs/2409.12184)

## Important framing

The main scientific claim should not be "more tokens always help". It should be:

- medical VQA has uncertainty that is concentrated in a minority of hard cases,
- extra test-time compute improves reliability selectively on those hard cases,
- the compute gain is justified by calibration, selective accuracy, and hard-case rescue rate.

## GPU rule

All scripts in this folder are written to run on `cuda:3` only. Do not use multi-GPU sharding.
