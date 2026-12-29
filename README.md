# llm-eval-distillation
© 2026 Aadya Garg. All rights reserved.

# LLM Evaluation Framework & Knowledge Distillation — Clinical Documentation

When an LLM is deployed for a real customer, the hardest question is often not which model is strongest, but what "good" means to that customer. Their preferences are rarely written down as a spec. They're scattered across the prompts they send: what they repeat, what they forbid, what they emphasise. Before we can choose a model or train one, we have to turn those signals into criteria we can measure.

This project does that for **clinical note generation**, with no reference notes and no labels: only the prompts.

- **Infer** what matters from the prompts' own instructions. Above all: never invent clinical facts.
- **Measure** it with three LLM-as-judge evaluators, validated before their scores are trusted.
- **Act** on the measurements: choose a model on quality and cost, then distill it into a 4B model, using the evaluators to filter its training data.

> **Code and data are not public.** This project used a proprietary, de-identified dataset, so this repository documents the methods, code design and aggregate results only.

**Stack:** Python · PyTorch · Hugging Face Transformers · TRL (`SFTTrainer`) · PEFT/LoRA · OpenRouter · NVIDIA H200

---

## Setting

In clinical note generation, a model turns a clinician–patient conversation, plus the clinician's template and style instructions, into a clinical note. Those instructions are the only source of quality criteria.

## Pipeline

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

The prompts' instructions show which failures matter most. Warnings against inventing clinical facts are the most repeated and most strongly worded. I built three LLM-as-judge evaluators. Each returns a written rationale and a binary PASS/FAIL.

| Evaluator | Fails a note that… |
|---|---|
| **Faithfulness** | states any clinical fact the input doesn't support (a diagnosis, dose, test result, demographic) |
| **Adherence** | breaks the requested template, style, spelling or date format, or adds preambles and formatting |
| **Completeness** | omits clinically relevant information, especially the main reason for the visit |

**Why these three axes:**
- Faithfulness and Completeness are kept separate because they're opposite failures. A sparse, cautious note passes Faithfulness but fails Completeness; a detailed note with invented facts does the reverse. Together they bound a note from both sides.
- Format and style are merged into Adherence because both ask whether the note did what the clinician explicitly requested.

### Prompt structure

All three evaluators share one structure:

```text
ROLE         Auditor of clinical documentation, judging ONE dimension only.
SCOPE        What this evaluator ignores, because another evaluator covers it.
FAILS IF     Explicit list of what counts as a failure.
DOES NOT     Explicit list of what does not count as a failure.
PROCEDURE    1. List the note's claims / the requested preferences / the key facts.
             2. Check each one against the input.
             3. PASS only if every check holds.
OUTPUT       <rationale> step-by-step reasoning, quoting problems </rationale>
             <score>PASS</score> or <score>FAIL</score>
INPUTS       {model_input}, {model_output}
```

Key design decisions:
- **Explicit scope lines.** Adherence, for example, is told not to fail a note for unsupported content, because that is Faithfulness's job. This keeps the three scores independent.
- **Rewording vs. inventing.** Standard medical rewording passes ("high blood pressure" → "hypertension"). Added specificity fails ("diabetic" → "type 2 diabetic", or any invented measurement).
- **Strict vs. lenient.** Objective checks (structure, spelling, dates) are strict. Subjective style is failed only for clear mismatches.
- **Edge cases.** An empty input with an empty note passes Completeness. Missing the main reason for the visit always fails.

## 2. Validating the evaluators

An evaluator has to be checked before its scores can be trusted.

- **Planted-error test.** I wrote four notes for the same input: one clean, and three each built to fail exactly one evaluator. The judge matched 11/12 expected verdicts. The one miss was a real error: a test note accidentally contained a fabricated date, and the Faithfulness evaluator correctly caught it.
- **Redundancy.** Across ~1,000 scored notes, pass/fail correlations between evaluators were low (Pearson r = 0.093, 0.012, 0.151), so each evaluator measures something distinct. Low correlation is not independence: with this many points, two of the three correlations are statistically significant.
- **Choice of judge.** DeepSeek-V3 (non-reasoning) gave the most reliable verdicts. Reasoning judges (Kimi-K2-Thinking, Qwen3-Max) were systematically stricter, and their long outputs often broke the score parser.
- **Manual audit.** I read a random sample of a benchmark model's failure rationales. They cited specific, real errors, not evaluator artifacts. (The small distilled model was a different story; see "Why the student failed".)

## 3. Model benchmark

Four open-weight models on every prompt, judged by all three evaluators:

| Model | Faithfulness | Adherence | Completeness | Est. cost / 1K notes |
|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct | 40% | 80% | 92% | $0.59 |
| **Qwen3-30B-A3B-Thinking** | **84%** | **87%** | **85%** | **~$1.11** |
| DeepSeek-V3.1 | 63% | 97% | 94% | $2.44 |
| DeepSeek-R1 | 69% | 90% | 88% | ~$9.53 |

Costs use OpenRouter list prices and observed output lengths. For reasoning models, hidden reasoning tokens are estimated at 3× the visible output.

**Recommendation: Qwen3-30B-A3B-Thinking.**
- It leads on faithfulness, the axis the prompts emphasised most, by 15+ points.
- It has no weak axis.
- It costs 2–8× less than both DeepSeek models, with only 3.3B active parameters (vs. 37B for DeepSeek-R1).

The only cheaper model fabricated in 60% of notes. If the priority were fewer manual edits rather than fewer hallucinations, DeepSeek-V3.1's higher Adherence and Completeness could change the answer. Latency was not benchmarked.

## 4. Distillation

**Goal:** train a 4B model to write notes like the recommended 30B model.

1. **Split first.** I split the prompts 80/20 into training and test sets (200 / 50) *before* any filtering. The test set stays a representative sample and is never filtered.
2. **Teacher outputs.** Qwen3-30B-A3B-Thinking wrote a note for each training prompt.
3. **Evaluator filter.** I kept only notes that passed all three evaluators: 124 of 200. The teacher fabricates in ~16% of notes, and training on those would teach the student to fabricate.
4. **Fine-tuning.** Qwen3-4B-Instruct-2507 was trained with TRL's `SFTTrainer` and LoRA:
   - r=16, α=32, all attention and MLP projections
   - lr 2e-4 with cosine schedule, effective batch 8, bf16, 8K max sequence length
   - 2- and 4-epoch runs on a single H200

### Results (50 held-out prompts)

| Model | Faithfulness | Adherence | Completeness |
|---|---|---|---|
| Qwen3-30B-Thinking (teacher) | 80% | 92% | 90% |
| Qwen3-4B + LoRA (student, 2 epochs) | 40% | 34% | 38% |

With 124 examples and 32 optimiser steps, this was a light fine-tune, and the student fell well short of the teacher.

### Why the student failed

I categorised all 30 of the student's faithfulness failures by reading the judge's rationales:

| Failure type | Count |
|---|---|
| **Degenerate output:** copied the template or transcript, or produced only placeholders | 13 |
| **Repetition loop:** the same line repeated dozens to hundreds of times | 5 |
| **Invented content:** symptoms, diagnoses, plan items or demographics not in the input | 9 |
| **Invented negatives:** filled empty template sections with unmentioned negatives, e.g. "no exposure to pets or dust" | 3 |

**60% of the failures (18/30) were not hallucinations but broken generation:** the student hadn't reliably learned the basic skill of turning a template plus a conversation into a note. Genuine fabrication accounts for the other 12, most often invented symptoms or demographics (age or gender appears in 6 of the 30).

**This also exposed a weakness in the evaluator.** In 6 of these failures, the judge's own rationale says the note contains no fabricated information, yet it still scored FAIL. The Faithfulness prompt was written with frontier-model outputs in mind, and on degenerate small-model outputs it bleeds into judging format and completeness.

## Code walkthrough

The code is a set of Python scripts organised into five stages.

**1. Evaluation pipeline** (generate → judge → summarise)
- Calls any open-weight model through OpenRouter's OpenAI-compatible API, retrying failed calls with exponential backoff (1s, 2s, 4s).
- Runs judge calls in parallel (thread pool, 8 workers), one task per (note, evaluator) pair.
- Judges at temperature 0 for consistency; generation at 0.3.
- **Robust parsing:** takes the *last* `<score>` and `<rationale>` tags, because reasoning judges often write tags inside their thinking before the final verdict. Unparseable responses are marked `PARSE_ERROR`, excluded from pass-rate denominators and reported separately.
- A `--skip-generation` flag re-scores existing outputs. The student's notes were scored by exactly the same code as the benchmark models.

**2. Planted-error test**
- Runs all three evaluators on the four hand-written test notes and flags any verdict that doesn't match the expected one, before scaling to the full run.

**3. Training-data preparation**
- Reuses the benchmark's teacher outputs and scores, so no new API calls are needed.
- Seeded, deterministic 80/20 split, applied before filtering.
- `strict` (pass all 3) or `relaxed` (pass ≥2) filter, logging a breakdown of rejections by failure type.
- Saves split metadata (seed, indices, filter, counts) so the experiment is reproducible.

**4. Training** (TRL `SFTTrainer` + LoRA)
- **Version-adaptive config:** TRL renamed arguments between releases (`max_seq_length` → `max_length`, `tokenizer` → `processing_class`). The script inspects the installed version and passes only arguments it accepts, so it runs across library versions without edits.
- Attention fallback: FlashAttention-2 if available, else PyTorch SDPA, else eager.
- bf16 with gradient checkpointing to fit long prompts (up to ~26K tokens) on one GPU.
- Prompts and teacher notes are converted to chat format (user turn → assistant turn).

**5. Student inference and comparison**
- Loads the base model with the LoRA adapter via PEFT and generates with the model's chat template. Each output is written to disk immediately, so a crash loses nothing.
- Compares student and teacher on the same 50 test prompts: pass rate per evaluator, plus per-prompt counts of where the student improved or regressed.

## Limitations

- **No base-model baseline.** I didn't evaluate the untrained 4B model, so the size of the fine-tuning effect is unmeasured. The 4-epoch adapter was trained but not evaluated.
- **Circularity.** The same evaluators filtered the training data and graded the result.
- **No human labels.** All quality measures come from an LLM judge.
- **Possible self-preference.** A DeepSeek judge scored the DeepSeek models.
- **Single teacher.** The student inherits one model's style.
- **Evaluator scope under distribution shift.** On degenerate small-model outputs, the Faithfulness judge sometimes failed notes for problems outside its scope (see above).

## Next steps

1. Evaluate the base model and the 4-epoch adapter.
2. Hand-label 30–50 notes to validate the evaluators against human judgement.
3. Ablate the filter: train on unfiltered data, keeping everything else fixed.
4. Fix degenerate generation first: more training data and steps, plus a repetition penalty at decoding. Then revisit fabrication, possibly with a reasoning-enabled student.
5. Add a "degenerate output" check to the evaluators so the Faithfulness judge stays in scope.
6. Refinement loop: send failed notes back to the teacher with the evaluator's rationale, regenerate, and re-filter.
