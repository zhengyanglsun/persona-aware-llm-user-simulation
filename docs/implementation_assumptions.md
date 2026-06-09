# Implementation-assumption table (paper-based independent reproduction)

> Source: Choongwon Park. 2025. *LLM as User Simulator.* SIGIR '25. DOI 10.1145/3726302.3730224.
>
> Every protocol detail that is not explicitly stated in Park 2025 is recorded here with one of three labels:
>
> - **PAPER-AMBIGUITY** — the paper underspecifies; multiple readings possible.
> - **IMPLEMENTATION ASSUMPTION** — we pick a defensible default; documented but not necessarily ablated.
> - **ROBUSTNESS TARGET** — this assumption will be swept in Layer-6 robustness to bound its effect on conclusions.
>
> Items marked `(paper-explicit)` are not assumptions and are reproduced verbatim.

## Open assumptions (highest-risk)
1. **A24** — random/Contriever blend ratio (largest single source of reproduction uncertainty).
2. **A28** and **A15** — next-click sampling temperature + softmax restriction scope (shape the target distribution NRMS trains against).
3. **A57** — Adressa preprocessing (read-time threshold likely silent driver of Adressa-specific deltas).

## Table

| ID | Detail | Park ref | Label | Chosen default | Plausible alternatives | Expected impact | Robustness sweep |
|---|---|---|---|---|---|---|---|
| A01 | Llama-3.1-70B variant (base vs Instruct) | §3, §4.1 | PAPER-AMBIGUITY | `meta-llama/Llama-3.1-70B-Instruct` | Base + few-shot prefix | medium | Layer-6 on 1k slice |
| A02 | Serving framework | §4.1 | PAPER-AMBIGUITY | vLLM 0.6.x, FP16 weights, `logprobs=20` | HF Transformers; TGI; SGLang | small | A03 parity test (vLLM vs HF, max-abs-diff < 1e-4) |
| A03 | Numerical precision / weight dtype | not stated | IMPLEMENTATION ASSUMPTION | bf16 weights, FP32 softmax accumulator | FP16; INT8; FP8 | small to medium | Layer-6 1k slice |
| A04 | Quantization | not stated | ROBUSTNESS TARGET | none (full bf16) | AWQ-INT4; GPTQ-INT4; FP8 | medium | Layer-6 bf16 vs AWQ-INT4 |
| A05 | KV-cache dtype | not stated | IMPLEMENTATION ASSUMPTION | bf16 | FP8 | small | none |
| A06 | Context window | not stated | IMPLEMENTATION ASSUMPTION | 8192 tokens | 4096; 16k; 32k | small | static prompt-length assertion |
| A07 | Max generated tokens | not stated | IMPLEMENTATION ASSUMPTION | 1 (single-token FIRST) | 2-3 safety margin | small | sanity test |
| A08 | Tokenizer normalization | not stated | IMPLEMENTATION ASSUMPTION | default Llama-3.1 tokenizer, no NFC/NFKC overrides | NFKC pre-normalization | small | none |
| A09 | Logit extraction method | §3 "FIRST" | PAPER-AMBIGUITY | logits at position 0, restricted to 20 identifier ids, softmax over those 20 only | full-vocab softmax then renorm to 20 | small to medium | A03 parity + 500-prompt ablation |
| A10 | Logit-bias use | not stated | IMPLEMENTATION ASSUMPTION | none | +inf bias on 20 letter tokens | small | optional 200-prompt diff |
| A11 | Identifier token mapping for L=20 | §4.1 ("L=20 ≤ 26 alphabet") | IMPLEMENTATION ASSUMPTION | uppercase A,B,...,T 1:1 to candidates 1..20 | lowercase; digits; bracketed | small | A09/A11 ablation on 1k slice |
| A12 | Single-token tokenization of identifiers | not stated | IMPLEMENTATION ASSUMPTION | verify each of "A".."T", " A".." T", "\nA".."\nT" tokenizes to single token; pick best variant | multi-piece fallback | small | startup assertion |
| A13 | Whitespace / newline preceding identifier | not stated | IMPLEMENTATION ASSUMPTION | prompt ends with `\nAnswer: ` | leading space variants | small | 200-prompt comparison |
| A14 | Case sensitivity | not stated | IMPLEMENTATION ASSUMPTION | uppercase only | sum upper+lower mass per letter | small | diagnostic |
| A15 | Softmax restriction | §3 "FIRST" | PAPER-AMBIGUITY | softmax over 20 identifier logits | full-vocab softmax then slice | small to medium | 1k-slice sweep |
| A16 | Random candidate sampler seed scheme | not stated | IMPLEMENTATION ASSUMPTION | `numpy.random.default_rng(seed=hash(user_id, step_idx))` | single global seed | small | 3-seed variance report |
| A17 | Contriever model id | §3, ref [12] | IMPLEMENTATION ASSUMPTION | `facebook/contriever` | `facebook/contriever-msmarco`; `facebook/mcontriever` | small to medium | Layer-6: swap to mContriever for Adressa/EB-NeRD |
| A18 | Contriever embedding input text | not stated | IMPLEMENTATION ASSUMPTION | title only, truncated to 64 BPE tokens | title + abstract (256); title + body (256 chars) | medium | Layer-6 on EB-NeRD |
| A19 | User-history embedding aggregation | not stated | IMPLEMENTATION ASSUMPTION | mean-pool of per-article embeddings | max-pool; recency-weighted | small | toy-embedding test |
| A20 | Similarity metric for retrieval | not stated | IMPLEMENTATION ASSUMPTION | cosine similarity | dot product | small | sanity test |
| A21 | Retrieval tie-breaking | not stated | IMPLEMENTATION ASSUMPTION | stable sort, break ties by article id ascending | random tie-break | small | determinism test |
| A22 | Retrieval frequency | not stated | IMPLEMENTATION ASSUMPTION | re-retrieve at every simulation step (history changes) | once per user at step 0 | small to medium | Layer-6 1k slice |
| A23 | Retrieval deduplication vs history | not stated | IMPLEMENTATION ASSUMPTION | exclude any article already in `H^u_i` from candidate pool | allow re-recommendation | small | sanity test |
| A24 | Random / Contriever blend ratio | §3 says both used | PAPER-AMBIGUITY | 50/50 user-level split (assignment by hashed user id) | concat-then-truncate per step; per-step random choice | medium | Layer-6: pure-random vs pure-Contriever vs 50/50 |
| A25 | Permutation generation | not stated | IMPLEMENTATION ASSUMPTION | T=3 random distinct permutations rng-seeded by `(user_id, step_idx)` | Latin-square; cyclic shifts | small | sanity test; shifts vs random |
| A26 | Same L candidates across permutations | §3 implies "order permutations" | IMPLEMENTATION ASSUMPTION | same L=20 candidates, only order changes; letters re-assigned per permutation | different L draws per permutation | small | sanity test |
| A27 | Permutation averaging arithmetic | §3 averaging | (paper-explicit) | `p_{i,j} = (1/T) Σ_t p^{(t)}_{i,j}` after un-permuting letters back to candidate ids | geometric / log / trimmed mean | small | sanity test |
| A28 | Next-click sampling temperature | §3 "sampling from this distribution" | PAPER-AMBIGUITY | T=1.0 | T=0.7; argmax | medium | Layer-6 1k slice |
| A29 | Next-click sampling top-k/top-p | not stated | IMPLEMENTATION ASSUMPTION | none (full categorical over 20) | top-5 | small | Layer-6 with T=1.0 + top-5 |
| A30 | Next-click tie-breaking | not stated | IMPLEMENTATION ASSUMPTION | `numpy.random.choice(p=...)`; ties resolved by `p` order | argmin id | small | determinism test |
| A31 | Prompt template "Connect History" formatting | Fig. 1 | PAPER-AMBIGUITY | reconstruct per Fig 1: `(News A: <title>) -> (News B: <title>) -> ...`; `Candidate A. <title>` ... `Candidate T. <title>`; final instruction `Which candidate is the user most likely to click next? Answer with a single letter.` | numbered history with timestamps; bulleted candidates | medium | Layer-6 paraphrase on 1k slice |
| A32 | History ordering | not stated | IMPLEMENTATION ASSUMPTION | oldest first (matches Fig 1 arrow) | newest first | small to medium | Layer-6 reverse on 1k slice |
| A33 | Max title length in prompt | not stated | IMPLEMENTATION ASSUMPTION | 30 whitespace-separated tokens per title | 50; no truncation | small | A06 prompt-length check |
| A34 | Abstract / category inclusion in prompt | not stated | IMPLEMENTATION ASSUMPTION | titles only (matches Fig 1) | +category; +1-sentence abstract | small to medium | Layer-6 on MIND only |
| A35 | Trailing-instruction wording | not stated | IMPLEMENTATION ASSUMPTION | fixed wording in A31 | three paraphrases | small | Layer-6 paraphrase test |
| A36 | Simulated user count = 10,000 | §4.1 | (paper-explicit) | 10,000 per dataset | n/a | n/a | n/a |
| A37 | Simulated user selection | not stated | IMPLEMENTATION ASSUMPTION | uniform random sample of 10k from real users in supervised-training split with ≥1 prior click; rng seed=42 | all users with \|H\|≥5; cold-start only | medium | Layer-6: different seed; min-history sweep |
| A38 | Per-user starting history | not stated | IMPLEMENTATION ASSUMPTION | start from empty `H^u_0 = []`; first candidate set from random sampler | first real click; first M real clicks | medium | Layer-6 empty vs real-history-seeded |
| A39 | M = 25 | §4.1 | (paper-explicit) | 25 | n/a | n/a | stop at len(H^u)==25 |
| A40 | NRMS self-attention heads | not stated | IMPLEMENTATION ASSUMPTION | 16 heads (Wu et al. 2019) | 8; 12 | small | none |
| A41 | NRMS hidden dim | not stated | IMPLEMENTATION ASSUMPTION | 768 (DistilBERT); user encoder hidden 256 | 400 (original NRMS) | small | none |
| A42 | NRMS dropout | not stated | IMPLEMENTATION ASSUMPTION | 0.2 | 0.1; 0.3 | small | none |
| A43 | NRMS user-history length cap | not stated | IMPLEMENTATION ASSUMPTION | 50 most-recent clicks | 25; 100 | small | none |
| A44 | NRMS max title length | not stated | IMPLEMENTATION ASSUMPTION | 32 BPE tokens | 30 word tokens | small | none |
| A45 | DistilBERT freezing | not stated | IMPLEMENTATION ASSUMPTION | unfrozen (fine-tuned end-to-end) | frozen | medium | Layer-6 frozen ablation |
| A46 | DistilBERT checkpoint per language | not stated | IMPLEMENTATION ASSUMPTION | MIND `distilbert-base-uncased`; Adressa `distilbert-base-multilingual-cased`; EB-NeRD `distilbert-base-multilingual-cased` | language-specific distilled variants | medium | Layer-6 language-specific vs multilingual |
| A47 | Tokenizer max length (NRMS encoder) | not stated | IMPLEMENTATION ASSUMPTION | 32 with truncation, no static padding | 64 with static padding | small | none |
| A48 | KL direction | §3.2 KL eq. | IMPLEMENTATION ASSUMPTION | `KL(P_target \|\| P_predicted)` as written | reverse KL | medium | sanity test T-15; 1k-user ablation |
| A49 | KL numerical epsilon | not stated | IMPLEMENTATION ASSUMPTION | add `1e-12` to predicted probs before log | log-sum-exp; `1e-8` | small | numerical test T-16 |
| A50 | Label smoothing on KL target | not stated | IMPLEMENTATION ASSUMPTION | none | uniform mix 0.01 | small | none |
| A51 | Validation split fraction | §4.1 "a portion" | PAPER-AMBIGUITY | 5 % of simulated-user trajectories held out | 10 %; 1 % | small | Layer-6 10 % on one dataset |
| A52 | Shuffling | not stated | IMPLEMENTATION ASSUMPTION | shuffle per epoch, rng seed=42 | no shuffle | small | none |
| A53 | Gradient clipping | not stated | IMPLEMENTATION ASSUMPTION | `max_norm = 1.0` | none; 5.0 | small | none |
| A54 | LR warmup | not stated | IMPLEMENTATION ASSUMPTION | linear warmup over first 10 % of steps | none; 1k steps | small | none |
| A55 | Weight decay | not stated | IMPLEMENTATION ASSUMPTION | 0.01 (AdamW default) | 0; 0.1 | small | none |
| A56 | Mixed precision | not stated | IMPLEMENTATION ASSUMPTION | bf16 autocast on encoder; FP32 KL | FP16 | small | none |
| A57 | Adressa preprocessing | §4.1 ref [39] | PAPER-AMBIGUITY | filter users with <5 clicks; chronological split last 24 h test, prior 24 h val, rest train; "click" = view event with read time > 10 s | different cutoffs; all events as clicks | medium | Layer-6 vary read-time threshold {0, 10, 30}s |
| A58 | EB-NeRD version | §4.1 | IMPLEMENTATION ASSUMPTION | EB-NeRD-small (current release at download); document SHA-256 | EB-NeRD-large | small | none |
| A59 | EB-NeRD news pool definition | §4.1 | (paper-explicit) | simulation pool = EB-NeRD-small-train news | n/a | n/a | n/a |
| A60 | MIND eval candidate set | §4.1 | IMPLEMENTATION ASSUMPTION | per-impression candidates from MINDsmall-dev impression file (standard MIND eval) | all-news ranking | medium | document; not swept |
| A61 | Random seeds | not stated | IMPLEMENTATION ASSUMPTION | top-level seed=42; numpy/torch/transformers/vLLM all seeded; per-user `seed_base + hash(user_id)` | single global seed | small | multi-seed run with {1, 2, 3} |
| A62 | Article-separation enforcement | §4.1 | IMPLEMENTATION ASSUMPTION | build eval article-id set; assert simulator startup intersection is empty; drop overlaps | hashed checksum | n/a | sanity test T-18 |
| A63 | Cold-start users in the 10k | not stated | IMPLEMENTATION ASSUMPTION | allow `\|H_u\|=0` at simulation start | exclude no-history users | medium | Layer-6 cold-start vs real-history-seeded |
| A64 | Latency measurement scope | §4.1 metrics | IMPLEMENTATION ASSUMPTION | ms/rec = wall time of NRMS forward pass per impression at batch 1 on single A100, warm cache; exclude data loading | include loading; batch 64 amortized | small | report batch=1 only |
| A65 | Eval batching | not stated | IMPLEMENTATION ASSUMPTION | per-impression eval, no cross-impression batching | batched eval | n/a (metrics unchanged) | none |
| A66 | Persona window (Phase 2 only) | n/a — our extension | IMPLEMENTATION ASSUMPTION | persona from training-split impressions only; validation/test impressions never read | full history | medium | Phase-2 leakage test |
| A67 | Number of negatives K for supervised NRMS training | not stated | IMPLEMENTATION ASSUMPTION | K = 4 (standard NRMS recipe; Wu et al. 2019) | K ∈ {1, 9, 19} | medium | Layer-6: vary K on a 1k-impression slice |
| A68 | Pooling on DistilBERT last hidden states for the news vector | not stated | IMPLEMENTATION ASSUMPTION | additive attention over token positions (NRMS-style) followed by linear projection to user_hidden | [CLS] only; mean-pool of token embeddings | small to medium | Layer-6: swap to [CLS]-only on a 1k-impression slice |
