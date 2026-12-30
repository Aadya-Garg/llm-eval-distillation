# llm-eval-distillation
© 2026 Aadya Garg. All rights reserved.

When an LLM is deployed for a real customer, the hardest question is often not which model is strongest, but what "good" means to that customer. Their preferences are rarely written down as a spec. They're scattered across the prompts they send: what they repeat, what they forbid, what they emphasise.

This project does that for **clinical note generation**, with no reference notes and no labels, only the prompts:

- **Infer** what matters from the prompts' own instructions. Above all: never invent clinical facts.
- **Measure** it with three LLM-as-judge evaluators, validated before their scores are trusted.
- **Act** on the measurements: choose a model on quality and cost, then distill it into a 4B model, using the evaluators to filter its training data.

> Code and data are private. This page covers the method and aggregate results.

**Stack:** Python · PyTorch · Hugging Face Transformers · TRL (`SFTTrainer`) · PEFT/LoRA · OpenRouter · NVIDIA H200

```mermaid
flowchart LR
    P[Prompts] --> G[Generate notes<br/>4 open-weight models]
    G --> J[3 LLM-as-judge evaluators<br/>~1K notes, 3K+ judgments]
    J --> B[Benchmark + cost analysis]
    B --> T[Pick teacher:<br/>Qwen3-30B-Thinking]
    P --> S[Split first:<br/>200 train / 50 test]
    T --> F[Filter train notes:<br/>pass all 3 evaluators → 124]
    S --> F
    F --> L[LoRA fine-tune<br/>Qwen3-4B with TRL]
    L --> I[Generate on 50 test prompts]
    I --> J2[Same evaluators<br/>student vs. teacher]
```

## 1. Evaluators

Each evaluator returns a written rationale and a binary PASS/FAIL.

| Evaluator | Fails a note that… |
|---|---|
| **Faithfulness** | states a clinical fact the input doesn't support |
| **Adherence** | breaks the requested template, style or format |
| **Completeness** | omits clinically relevant information |

Faithfulness and Completeness are deliberately separate: a sparse note passes one and fails the other, a detailed note with invented facts does the reverse.

**Validation, before trusting the scores:**
- **Planted errors:** on hand-written test notes, each built to fail one evaluator, the judges matched 11/12 expected verdicts. The one miss was a real error in a test note, which the judge correctly caught.
- **Distinct signals:** pass/fail correlations between evaluators were low (Pearson r ≤ 0.15 over ~1K notes), so each measures something different.

## 2. Model selection

| Model | Faithfulness | Adherence | Completeness | Est. cost / 1K notes |
|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct | 40% | 80% | 92% | $0.59 |
| **Qwen3-30B-A3B-Thinking** | **84%** | **87%** | **85%** | **~$1.11** |
| DeepSeek-V3.1 | 63% | 97% | 94% | $2.44 |
| DeepSeek-R1 | 69% | 90% | 88% | ~$9.53 |

**Recommendation: Qwen3-30B-A3B-Thinking.** It leads on faithfulness, the axis the prompts stress most, has no weak axis, and costs 2–8× less than both DeepSeek models.

## 3. Distillation

- Split prompts 200 train / 50 test **before** filtering, so the test set stays representative.
- Kept only teacher notes that passed all three evaluators: **124 of 200**.
- Fine-tuned Qwen3-4B-Instruct with TRL `SFTTrainer` + LoRA (r=16, all attention and MLP projections).

| Model (50 held-out prompts) | Faithfulness | Adherence | Completeness |
|---|---|---|---|
| Qwen3-30B-Thinking (teacher) | 80% | 92% | 90% |
| Qwen3-4B + LoRA (student) | 40% | 34% | 38% |

**Error audit.** I read all 30 of the student's faithfulness failures:
- **60% degenerate generation:** copied the template or transcript, or looped on one line.
- **40% hallucinated clinical details:** invented symptoms, diagnoses or demographics.

These need different fixes: the first needs more training signal and better decoding, the second better data. The audit also caught the judge failing 6 notes its own rationale called fabrication-free, a scope leak on out-of-distribution outputs.

## Next steps

- **Fix degenerate generation first:** more training data and steps, plus a repetition penalty at decoding.
- **Harden the judges:** add a degenerate-output check so Faithfulness stays in scope.
- **Refinement loop:** send failed notes back to the teacher with the judge's rationale, regenerate, and re-filter.
