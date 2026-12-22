# Lease Intelligence — AI Review of Commercial Leases (Case Study)

An on-prem product that reviews commercial leases for in-house lawyers: it parses the contract,
flags risky clauses with a reason and a suggested edit, keeps the lawyer's decisions across
re-analysis, translates RU/EN/TR and answers questions about the contract, all on open-weight
models on a single 32 GB GPU.

The deep-dive (sections 3–6) is risk detection, which I took from **F1 0.51 to 0.83**, and the
approaches I tried, measured and dropped on the way.

> Built in production at a legal-tech company. Code, contracts and infrastructure belong to the
> company and are not published here. This document has the problem, the decisions with their
> trade-offs, the evaluation method and aggregate numbers only.

## 1. Problem

In-house lawyers review long commercial leases (Russian, with RU/EN/TR translation) on the tenant's side.
For **every clause** the system decides: *is this a risk for the tenant?* If yes, it gives a category
(catalogue of ~90 risk cases), a reason, a severity and a suggested edit inside a Word-like editor.

The hard part is **precision**. A lawyer stops trusting a tool that flags every second clause.

## System overview

```
PDF / DOCX ──► Clause tree ──► Risk analysis ──────────► Editor (Word-class, track changes)
              (document VLM)   detector → retrieval →     risk panel · versions · comments
                               LLM reason + edit                  │
                                      ▲                            ▼
                     Lawyer memory ◄──┴──── lawyer accepts / dismisses / edits
                  Translation RU/EN/TR · Assistant chat · Labelling tool → training data
            all model calls ─► one priority gate ─► vLLM on one RTX 5090 (32 GB)
```

| Component | What it does | Key decision (and its price) |
|---|---|---|
| **Ingestion** | PDF/DOCX → numbered clause tree | A 1.2B document VLM over the PDF text layer and OCR benchmark leaders: clauses intact **0.86 vs 0.26**. Price: 13% of GPU memory. |
| **Risk analysis** | Per clause: risk? category, severity, reason, redline | A calibrated detector decides and the LLM explains (sections 3–5). |
| **Editor** | Lawyers negotiate inside the document: track changes, versions, comments | Every clause carries a stable anchor (bookmark → content hash → position), so **re-analysis never resets a lawyer's accepted or dismissed risks**. Losing that work is the most expensive failure. |
| **Lawyer memory** | Remembers how a lawyer fixed a defect and recognises it in the next contract | Embeddings could not tell a *fixed* clause from a reworded risk: best ROC-AUC 0.65. An **8B LLM judge scored 0.95**. Cheap cosine pre-filter, then ≤ 3 judge calls per clause. |
| **Translation RU/EN/TR** | Whole contract, clause by clause, layout kept | Per-clause keys + JSON schema + parallel recovery of failed batches: **−38% time**, failures 7.08 → 1.79 per run; 80 clauses ≈ 1 min per language. |
| **Assistant** | Chat about the open contract | Local model by default, so no contract text leaves the server. Price: weaker than a 550B cloud model. Answers the judge cannot verify go to the lawyer. Measured on 20 fixed questions graded by code: 20/20, 4.6–6.5 s. |
| **Law corpus & calculators** | Statute lookup, penalty and indexation maths | **Off by default:** the corpus found the right article in only 4 of 8 answerable questions. Shipping it would add confident wrong citations. |
| **Labelling tool** | Separate app where lawyers label clauses | Produced the **8,384 labelled clauses** that the final detector's kNN vote uses: the data was the lever, not the prompt. |
| **Scheduling** | One GPU shared by everything | Priority gate *interactive > analysis > background*. Cache key includes a hash of prompts and settings, so a prompt change never serves stale results. |

### Architecture and stack

```
Browser (React SPA: contract list · editor · compare)
   │
nginx ──► FastAPI backend ──► analysis queue (RabbitMQ) ──► workers
              │                                              │
              ├─ PostgreSQL 16: contracts → clauses → risks, labelled corpus
              ├─ object storage (MinIO): originals, edited versions
              ├─ document conversion: DOCX ↔ editor format, PDF → clause tree
              └─ vLLM: risk model, translation, assistant, judge
```

- **Analysis pipeline:** DOCX is read directly (native numbering and structure). PDF and scans go
  through layout parsing first. Then the analysis produces clause-level results: `has_issue`,
  `reason`, `suggested_edit`. These are stored both as a file artefact and in the database. The
  original document is immutable, and lawyer edits are stored separately as versions.
- **Risk-case catalogue as data:** each risk case is a JSON spec with `category`, `severity`, `rationale`,
  `triggers` (action / object / condition), examples, a verdict and a reference edit. Every example
  points to a real clause in the labelled corpus, so it can be checked. One endpoint runs a single spec
  against any clause, which makes it a unit test for the model.
- **Frontend:** React 19 + TypeScript, hexagonal layers (contracts → domain → application → infrastructure → UI),
  with layer boundaries enforced in CI by dependency rules.
- **Stack:** Python · FastAPI · SQLAlchemy · PostgreSQL 16 · RabbitMQ · MinIO · vLLM · Qwen3 family ·
  TRL / PEFT · BGE-M3 / Qwen3-Embedding · React 19 · TypeScript · Vite · Syncfusion DocumentEditor · Docker · nginx.

Product rule that shaped many of these: **never fabricate a verdict.** An empty risk list and a
failed analysis must look different. A silent empty state reads as "this contract is clean".

## 2. Constraints

| Constraint | Consequence |
|---|---|
| Contracts are confidential | Open-weight models, self-hosted; no contract text leaves the server by default |
| One GPU: RTX 5090, 32 GB | Everything (detector + generator + document parser) must fit together |
| Interactive editor | A lawyer's request must not wait behind batch analysis or translation |
| Target | Precision ≥ 0.80 **and** recall ≥ 0.80 on held-out contracts |

## 3. Evaluation first

Before comparing models I fixed how they are measured:

- **Gold set:** 19 labelled contracts. **3 held out** (462 clauses, 77 risks, 58 of them labelled by lawyers).
- **Labels from an LLM are not ground truth.** Only lawyer-confirmed labels count.
- **Thresholds are picked on train only.** The val set is scored once per variant.
- **Strict precision:** a flag on a clause the lawyer left unmarked counts as a false positive.
  Real precision is therefore not lower than the reported one.
- **Noise check:** a variant must beat the incumbent by more than the run-to-run difference. Example:
  hybrid retrieval changed 3 of 80 verdicts, so it was treated as "no difference", not a win.

## 4. What I tried — and why I kept or dropped it

Held-out val, clause level:

| # | Variant | P | R | F1 | Verdict |
|---|---|---|---|---|---|
| 1 | Qwen3-30B-A3B, prompted (production at start) | 0.35 | 0.95 | 0.51 | 209 flags for 77 risks: unusable precision |
| 2 | Qwen3.6-27B, NVFP4 | 0.52 | 0.83 | 0.64 | better, but still too many false flags |
| 3 | Qwen3.6-35B-A3B, NVFP4 | 0.55 | 0.66 | 0.60 | bigger ≠ better here |
| 4 | Qwen3.8-27B, NVFP4 | 0.62 | 0.68 | 0.65 | precision up, recall down |
| 5 | 9B **decision model**: one yes/no per clause → P(yes), threshold 0.64 tuned on train | 0.70 | 0.73 | 0.71 | ~30 clauses/s; best single model |
| 6 | decision model **AND** 27B LLM | 0.79 | 0.64 | 0.71 | precision bought with recall |
| 7 | decision model **OR** 27B LLM | 0.50 | 0.92 | 0.65 | recall bought with precision |
| 8 | **Stacker:** decision model + kNN vote over 8,384 labelled clauses (Qwen3-Embedding-0.6B) | **0.82** | **0.83** | **0.83** | only variant to meet the 0.80/0.80 target |

**Main finding:** generative LLMs plateaued around **F1 ≈ 0.65** however they were prompted or combined.
Every trick (stricter prompt, AND/OR ensembles) moved the point along the precision–recall curve
instead of moving the curve. The jump came from changing the *shape* of the problem: a calibrated
yes/no score per clause plus evidence from similar labelled clauses.

**Honest caveat:** the stacker was selected from 4 stacker variants on the same val set, so its
0.83 is slightly optimistic (winner's curse). The next step is to confirm it on fresh contracts.

### Other decisions, each settled by a measurement

| Question | Options | Measured | Decision | Price paid |
|---|---|---|---|---|
| Retrieval of precedents for the analysis | dense (BGE-M3) vs hybrid (dense + BM25, RRF k=60) | 80 val clauses: F1 0.75 vs 0.75; hybrid +2 false positives | **keep dense** | no recall gain from BM25 on rare wording |
| "Is this the same defect the lawyer already fixed?" | embeddings / reranker vs LLM judge | ROC-AUC on 25 pairs: best embedding 0.65, reranker 0.41, **8B judge 0.95** | **LLM judge** after a cheap cosine pre-filter | extra LLM calls (≤ 3 per clause) |
| PDF → clause tree | text layer, Docling, OCR leaders of public benchmarks, document VLM | clauses intact: text layer 0.26, **1.2B document VLM 0.86** | **document VLM** | 13% of GPU memory, 1.7 pages/s |
| Detector + 27B generator on one GPU | bf16 detector + 27B | do not fit in 32 GB together | cascade: detector gates, LLM only explains flagged clauses | sequential loading / scheduling |
| Who builds the lawyer-vs-AI table | LLM fills it vs code builds it | — | **code** | less flexible, but the table stays evidence about the model |

## 5. Fine-tuning (LoRA SFT)

- **Base:** Qwen3-30B-A3B. **Stack:** TRL `SFTTrainer` + PEFT, optional QLoRA (4-bit NF4, double quantisation).
- **Setup:** r = 16, α = 32 on q/k/v/o; lr 1e-4, cosine, 3% warm-up, 2–3 epochs; loss on the assistant turn only.
- **Data:** built from the risk-case specifications plus hard negatives sampled from analysed contracts (~300 examples).
- **Serving:** vLLM with `--enable-lora`, adapter loaded separately (not merged), so base and adapter can be compared
  on the same server.
- **Result:** no head-to-head P/R/F1 against the prompted base was recorded, which is a gap in hindsight.
  The observed failure: the LoRA model learned the output format but not the judgement, and left ~76% of
  the reasons for positive findings empty, so case templates had to fill them. With a few hundred examples,
  I moved the decision itself to a calibrated classifier: a 9B yes/no model with a threshold, now the gate in
  the product (F1 0.71). The LLM explains only the flagged clauses. Adding a kNN vote over labelled clauses
  reached 0.83 on the research bench (section 4).

## 6. Inference

- **Engine:** vLLM in production (llama.cpp for local development).
- **What mattered more than the engine:** feeding it. A profile showed a median of **8 of 64** request slots busy:
  the client, not the GPU, was the bottleneck. Fixing the client and recovering failed batches in parallel
  cut a translation run from **115.8 s to 72.0 s (−38%)** and failed batches from 7.08 to 1.79 per run.
- **Structured output:** JSON-schema `response_format`. One engine flag (`guided_json`) was silently ignored;
  the failure showed up only in metrics, so there is now a test for the answer shape.
- **Priority:** model calls are admitted *interactive > analysis > background*, after an analysis was seen
  waiting ~13 min behind background translation.
## 7. What I would do differently

1. **Build the gold set before choosing models.** The first weeks went to prompt tuning against impressions.
2. **Start with a calibrated classifier,** and use the LLM for explanations, not for the yes/no decision.
3. **Fresh contracts for the final number:** select on val, report on a set nobody looked at.
4. **Get lawyer labels for the 745 open flags,** so precision becomes exact instead of a lower bound.

## Skills shown

Evaluation design (held-out sets, strict metrics, noise awareness) · LoRA/QLoRA SFT with TRL/PEFT ·
open-LLM serving with vLLM (NVFP4, LoRA adapters, structured output, scheduling) · retrieval (dense, BM25, RRF) ·
LLM-as-judge vs embeddings · cascades and cost/quality trade-offs on a fixed GPU budget.
