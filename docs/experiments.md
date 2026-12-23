# Gist tokens with on-demand unfolding: status notes

Last updated December 22, 2026.

Goal: effectively unlimited context on consumer GPUs (a T4) without degrading recall. Sentence-end "gist" tokens stand in for raw tokens, and raw text is unfolded on demand for the few places the question needs. Target uses are recall over Wikipedia-scale text and over code.

Everything below ran on Llama-3.2-3B (4-bit nf4, LoRA r=16 on all linear layers) on MuSiQue. Short-context numbers use 180 dev questions (60 each of 2, 3 and 4 hops): the standard error on EM is about 0.037 overall and about 0.06 per hop count. The long-context tests use 60 questions (20 per hop count), where the standard error is about 0.06 overall. Differences under those sizes are noise.

## Architecture

**Gist token.** Each paragraph title and each sentence is its own line, closed by a newline token. That newline is the gist.

**Gist mask.** A token sees the sink (BOS), every earlier gist, and its own line. The question rows (the question and answer tokens after the last context line) see the sink, all gists and each other. Layer 0 keeps ordinary full attention (`MASK_FROM=1`), following SepLLM's hybrid first layer.

**Unfolding.** The question rows also see the raw tokens of the chosen paragraphs, from layer `RAW_FROM` up. The current setup has `RAW_FROM=1`, so every layer except layer 0.

**What is stored.** Layer 0 in full, plus the sink and the gists at every other layer. Measured on 66k tokens of prose this is 7.3% of the full KV (0.51 of 7.01 GiB), about half of it layer 0. The text itself is the source of truth and is kept, because KV and gists go stale when weights change.

**Exact recompute.** Under the gist mask, a chunk's KV at layers 1 and up depends only on its own tokens, the sink and the earlier gists' KV. Layer 0 additionally needs the earlier tokens' layer 0 KV, which depends only on the embeddings. So a chosen paragraph can be rebuilt from its text, and picks never change the context KV. Checked on the real 3B model:
- Rebuilding from a cache holding only layer 0, the sink and gists matches rebuilding from the full cache to fp16 noise.
- Dropping layer 0 breaks it (relative error 1.2 to 1.4).
- The two-stage path matches one masked forward pass (largest logit difference 0.03 to 0.05 on a range of about 29). Skipping the rebuild is off by 21 to 27.

**Selection.** For the question rows, take the attention mass that each paragraph's gist tokens receive, averaged over all heads in layers 12 to 15 (`SEL_LAYERS`), and renormalise over paragraphs. Training minimises cross-entropy of that distribution against the supporting paragraphs. The score uses the layer's own q and k projections over the keys the rows can see (sink, gists, question tokens), so no full attention matrix is needed.

**Two passes.** Raw reading from layer 1 means layers 12 to 15 also see raw text, so ranking and reading are separate passes:
- Pass A (rank): plain gist mask, run only through layer 15, selection loss. At inference this is a cheap pass over cached gists.
- Pass B (read): full depth, chosen paragraphs raw from layer 1, answer loss plus an LM loss on sampled context tokens. At inference the chosen paragraphs are rebuilt from text across all layers.

**Streaming and chunked prefill.** The dense T x T masks of the training notebooks cannot hold more than a few thousand tokens. A `Streamer` runs the model over the context in chunks of about 1,024 tokens (whole lines), keeps layer 0's keys and values for every token and only the sink and gists at layers 1 and up, and drops the other tokens' keys and values after each chunk. The question rows then read that cache. Checked against the dense gist mask on the real model at chunk sizes 1,024 and 64: selection score difference 3e-4 on a score scale of 0.14, same top 6. The rebuild-and-read path was checked against the dense two-pass read too.

**Training recipe.** Rounds one to four: each starts from the previous adapter and trains 250 updates of 4 examples on fresh examples, with the gold paragraphs plus distractors unfolded. Round four oversampled 3-hop and 4-hop questions and used hard distractors from the selector's own ranks, sets of 4, and 20% gold-only examples. Round five (`selread5`) trained 150 updates on contexts of 3k to 9k tokens, built by mixing a question's paragraphs with other questions' paragraphs (150 questions per hop count), starting from `selread4`.

## Results

### Short contexts (20 candidate paragraphs)

EM on 180 dev questions. "All@6" is the share of questions with every supporting paragraph in the top 6 by selection score.

| Run | Selection all@6 | EM gold paragraphs | EM selected | Note |
|---|---|---|---|---|
| full attention | n/a | n/a | 0.483 | same 3B, LoRA-trained |
| gist only | n/a | n/a | 0.161 | no unfolding |
| oracle_read | n/a | 0.589 | n/a | gold raw from layer 1, gold-only training |
| selread (round 1, raw from layer 16) | 0.700 | 0.450 | 0.306 (top 6) | |
| selread2 (round 2, raw from layer 16) | 0.761 | 0.411 | 0.344 (top 6) | |
| selread3 (round 3, raw from layer 1, two passes) | 0.756 | 0.494 | 0.428 (top 6) | 4-hop all@6 0.55 |
| selread4 (round 4, hop-balanced, hard distractors) | 0.767 | 0.539 | 0.417 (top 6), 0.400 (top 4) | selection flat, reader better |
| selread5 (round 5, 3k to 9k contexts) | 0.778 | not run | not run | answers measured at long context below |

Reading raw from layer 1 instead of 16 gained about 0.08 EM (gold 0.411 to 0.494, top 6 0.344 to 0.428). When every supporting paragraph was in the unfolded top 6, EM was 0.485 (136 questions); otherwise 0.25 (44 questions). Of 25 misses printed with all supports unfolded, roughly a third were answer-span mismatches that EM scores as wrong, for example "Scottish Parliament" against "Scottish Parliament Building".

### Selection probes (no training, on selread4)

- **Heads.** The best heads on a held-out selection set are mostly in layer 13. The top 4, 8, 16 and 32 heads gave all@6 0.750 to 0.767 against 0.767 for the average of all 96 heads. Reading with the top 16 heads: 0.433 at top 6 against 0.417. No gain.
- **Pooling the line gists into a paragraph score.** At 700 paragraphs, all@6 was 0.400 for the sum (as trained), 0.417 for the mean and for sum / sqrt(lines), and 0.200 for the title line alone. No gain. Sentence gists carry the signal.
- **Per-layer picks.** Each layer from 12 up using its own picks gave no gain (own top 6: 0.428, own top 3: 0.411) and raised the rebuild cost (1.69 and 1.05 against 1.00 for shared top 6), because the union of picks grows.
- **Re-ranking after reading.** Unfold the top 3, re-rank using the question rows' attention after reading them, add 1 or 3 more: EM 0.439 for both, within noise of shared top 3 or 6 (0.428).
- **Set size.** Top 3 matched top 6 (both 0.428) at half the raw tokens. Top 3 cannot cover a 4-hop question.

### Selection as the candidate set grows

60 questions. Each corpus holds the paragraphs of several questions (about 20 each) shuffled together, padded with other dev questions' paragraphs. Streamed prefill, same corpora for every row.

| Paragraphs | all@6 selread4 | all@6 selread5 | recall@6 selread5 | all@6 BM25 | 4-hop all@6 selread4 / selread5 |
|---|---|---|---|---|---|
| 20 | 0.800 | 0.833 | 0.936 | 0.233 | 0.50 / 0.60 |
| 100 | 0.717 | 0.750 | 0.906 | 0.117 | 0.35 / 0.45 |
| 300 | 0.500 | 0.600 | 0.835 | 0.117 | 0.15 / 0.20 |
| 700 | 0.400 | 0.450 | 0.740 | 0.100 | 0.05 / 0.15 |

Chance for a random paragraph landing in the top 6 at 700 candidates is 0.009. Round five improved all@6 at every size and did not regress on the 180 short dev questions (0.767 to 0.778). Each single gain is within noise, but all four rise together.

Share of supporting paragraphs found in the top 6 by distance from the question (700 paragraphs, 78k tokens):

| Distance | selread4 | selread5 |
|---|---|---|
| under 4k tokens | 1.000 (18) | 1.000 (18) |
| 4k to 16k | 0.697 (33) | 0.818 (33) |
| 16k to 64k | 0.588 (102) | 0.627 (102) |
| over 64k | 0.593 (27) | 0.704 (27) |

Distances beyond 3k tokens were not seen in the original training, and candidate count and distance are mixed in the size table. The padding paragraphs come from other questions, so they are easier distractors than the 19 that come with each question. Read this as a best case for selection at these sizes.

### Prefill speed and memory (measured, T4)

Chunked streaming prefill with `selread5` weights, all 28 layers, against stock full-attention prefill (the long-context notebook's own baseline):

| Tokens | Full attention | Gist chunked | Speedup | Peak GiB (full / gist) | Cache GiB | Full KV GiB | Cache share |
|---|---|---|---|---|---|---|---|
| 16k | 14 s | 11 s | 1.24x | 3.76 / 3.01 | 0.13 | 1.76 | 7.3% |
| 33k | 55 s | 23 s | 2.34x | 5.23 / 3.46 | 0.26 | 3.51 | 7.3% |
| 66k | 315 s | 49 s | 6.39x | 8.09 / 4.43 | 0.51 | 7.01 | 7.3% |

The first streaming version, which fed one line at a time, ran at 254 tokens/s (309 s for 78k tokens). Chunking brought that to about 1,340 tokens/s at 66k.

**Correction.** The 6.4x figure compares against a baseline that was slow at 66k. The read test below builds the full-attention KV cache in 2,048-token segments, which is the baseline that can also answer questions. Against that, the prefill speedup is 1.5x at 17k, 2.2x at 34k and 2.9x at 69k. Use 2.9x as the number at 69k. Neither baseline uses FlashAttention (the T4 has none), so a tuned baseline would narrow the gap.

### Reading at long context (the whole pipeline)

`selread5`, 60 questions per size (noise about ±0.06). The pipeline streams the corpus, scores every paragraph from the gist attention, rebuilds the top 6 from their text, reads the question over the cache plus those paragraphs and generates the answer. `rag bm25` is the `full` adapter reading only BM25's top 6 paragraphs with ordinary attention. `full attention` reads the whole context with the same adapter.

| Context | gist top 6 | gist gold | gist bm25 | rag bm25 | full attention |
|---|---|---|---|---|---|
| 17k tokens (150 paragraphs) | 0.367 | 0.500 | 0.233 | 0.233 | 0.383 |
| 34k (300) | 0.417 | 0.467 | 0.217 | 0.233 | 0.367 |
| 69k (600) | 0.283 | 0.417 | 0.217 | 0.233 | 0.300 |

Cost at 69k: prefill 52 s per corpus against 149 s for full attention (2.9x); peak GPU memory 4.1 GiB against 11.1 GiB; cache about 7% of full KV. Per-question answer time is 1.5 to 1.7 s for the gist pipeline (selection pass and rebuild included) against 0.6 s, 0.8 s and 1.6 s for full attention at 17k, 34k and 69k. The gist pipeline has no per-question speed advantage yet.

What it shows:
- Gist top 6 matches full attention within noise at all three sizes, and beats BM25 selection with the same reader by 0.13 to 0.20 EM at 17k and 34k and by 0.05 to 0.07 at 69k.
- Every arm falls at 69k, including gist gold (0.50 to 0.417) and full attention. Positions that far past the training range hurt the reader as well as selection.
- Selection costs 0.13 to 0.14 EM against gold. 4-hop EM is 0.05 to 0.15 for the gist arms.
- The only retrieval baseline is BM25. A trained dense retriever would probably do better.
- The peak memory shown for `rag bm25` in that run was inflated because the full-attention cache was still in memory. Ignore that column.

### Layer 0 probe (no training)

Layer 0 is full attention and holds about half of the gist cache, so the question was whether it can be a sliding window. Layer 0's attention measured on 12 contexts of about 2.3k tokens and one of 14.7k tokens:

| Share of attention on keys further back than | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| short contexts, mean head | 0.284 | 0.245 | 0.208 | 0.175 | 0.139 | 0.087 |
| short contexts, worst head | 0.699 | 0.642 | 0.566 | 0.519 | 0.463 | 0.328 |
| 14.7k context, mean head | 0.444 | 0.416 | 0.390 | 0.368 | 0.343 | 0.304 |
| 14.7k context, worst head | 0.897 | 0.875 | 0.862 | 0.852 | 0.832 | 0.780 |

Mean attention on the sink is 0.42 on short contexts and 0.29 on the long one; one head puts 0.998 of its attention on the sink. The `full` adapter looks the same.

Limiting layer 0 to the sink plus the last W tokens, with no retraining, on the 180 short dev questions:

| Layer 0 | all@6 | 4-hop all@6 | Answer NLL, gold unfolded |
|---|---|---|---|
| full attention | 0.778 | 0.550 | 0.477 |
| window 512 | 0.783 | 0.550 | 0.476 |
| window 256 | 0.789 | 0.567 | 0.478 |
| window 128 | 0.794 | 0.567 | 0.480 |
| window 64 | 0.794 | 0.567 | 0.481 |

A window costs nothing measurable at under 3k tokens, although some heads look far back, so that attention is diffuse averaging these tasks do not use. Layer 0's keys and values are a function of the token embeddings alone, so for the last W tokens they can be recomputed from text and the rest of the layer 0 cache dropped. Rebuilding a paragraph then needs only the preceding W tokens at layer 0. The long-context tests of this are in the next two sections.

### Layer 0 window at long context

`gist_long_read_window`, same corpora and questions as the read test, layer 0 limited to the sink plus the last 256 tokens, no retraining. EM, full layer 0 then window 256:

| Context | gist top 6 | gist gold | gist bm25 |
|---|---|---|---|
| 17k | 0.367 then 0.350 | 0.500 then 0.500 | 0.233 then 0.233 |
| 34k | 0.417 then 0.317 | 0.467 then 0.433 | 0.217 then 0.267 |
| 69k | 0.283 then 0.250 | 0.417 then 0.450 | 0.217 then 0.217 |

Selection all@6 with the window against full layer 0: 0.833 and 0.833 at 20 paragraphs, 0.750 and 0.783 at 100, 0.600 and 0.567 at 300, 0.450 and 0.450 at 700. The window moves each number by less than the noise, apart from gist top 6 at 34k (0.417 to 0.317), which sits at the edge of it. The projected cache with a real eviction was 3.8% of full KV.

### Against a dense retriever (windowed and evicted layer 0, no training)

`gist_vs_retriever`: layer 0 is windowed and really evicted (the cache holds only the sink and the last 256 tokens at layer 0), the rebuild of the chosen paragraphs is batched into one pass, and the retriever is BGE (`BAAI/bge-base-en-v1.5` with its query instruction), whose top 6 are read by the `full` adapter with ordinary attention. 60 questions, EM, noise about ±0.06.

| Paragraphs (tokens) | gist top 6 | gist gold | rag dense | rag bm25 | rag gold | full attention |
|---|---|---|---|---|---|---|
| 300 (34k) | 0.400 | 0.483 | 0.383 | 0.267 | 0.650 | 0.417 |
| 600 (69k) | 0.383 | 0.467 | 0.367 | 0.250 | 0.650 | out of memory |
| 900 (103k) | 0.200 | 0.450 | 0.300 | 0.233 | 0.633 | out of memory |

Cost:
- **Cache and memory.** The cache measured 0.140, 0.280 and 0.414 GiB, 3.7% of full KV. Gist peak memory was 2.66, 2.82 and 2.96 GiB. Full attention peaked at 6.95 GiB at 34k and ran out of memory at 69k and 103k, probably because the BGE model shared the GPU.
- **Setup per corpus.** Gist prefill took 18.2, 37.9 and 58.7 s. Full attention took 40.3 s at 34k.
- **Per question.** A gist answer took 1.11, 1.12 and 1.21 s against about 0.91 s for rag dense. Setup plus 100 questions: gist 129, 150 and 179 s; rag dense 92, 93 and 91 s; full attention 120 s at 34k.
- **Batched rebuild.** One pass for the 6 chosen paragraphs took the per-question time at 34k from 1.472 s to 1.122 s (rebuild 0.830 s to 0.455 s). Decode cost 0.45 s for 4 tokens, about 110 ms per token, which looks like Python overhead and not compute.

What it shows:
- **Selection and reading.** Gist top 6 ties BGE plus reader at 34k and 69k and loses at 103k (0.200 against 0.300). The earlier lead over BM25 came from a weak baseline.
- **Reader gap.** Gold paragraphs read alone score 0.65 (`rag gold`). The same paragraphs unfolded inside the gist context score 0.45 to 0.48, a gap of about 0.17. The selection gap (gold against top 6, both inside the gist context) is about 0.08 at 34k and 69k. The reader gap is the larger loss. Untested explanations: the question rows share their attention with hundreds of unrelated gists, and the paragraphs sit at positions far past the training range.
- **What gist buys.** Memory. At 103k tokens the gist cache is 0.41 GiB and the run peaked at 3.0 GiB, where full attention does not fit. On MuSiQue a retriever is as accurate and cheaper per question.
- **Where it has to win.** A task where one-shot retrieval from the question fails: code navigation, aggregation over scattered facts, anything where the right paragraph is not the one most similar to the question.

### Sparse reading and score fusion (no training)

`gist_reader_fusion`, same corpora and questions as `gist_vs_retriever`, `selread5`, layer 0 windowed and evicted. 60 questions, noise about ±0.06.

Selection, all@6 (recall@6 in brackets):

| Paragraphs | BGE | gist | fused (RRF, k=60) |
|---|---|---|---|
| 300 | 0.317 (0.649) | 0.567 (0.822) | 0.483 (0.778) |
| 600 | 0.300 (0.619) | 0.433 (0.719) | 0.433 (0.721) |
| 900 | 0.283 (0.593) | 0.400 (0.672) | 0.433 (0.710) |

At 300 paragraphs, 3-hop all@6 is 0.75 for gist and 0.20 for BGE; 4-hop is 0.15 and 0.05.

Reading, EM. "All" is the ordinary read, M is the number of other paragraphs whose gists the question rows still see (the chosen paragraphs' gists are always seen):

| Chosen paragraphs | Size | all | M50 | M10 | M0 |
|---|---|---|---|---|---|
| gold | 300 | 0.483 | 0.450 | 0.533 | 0.517 |
| gold | 600 | 0.467 | 0.467 | 0.517 | 0.550 |
| gold | 900 | 0.450 | 0.417 | 0.433 | 0.483 |
| gist top 6 | 300 | 0.400 | 0.383 | 0.433 | 0.433 |
| gist top 6 | 600 | 0.383 | 0.383 | 0.383 | 0.367 |
| gist top 6 | 900 | 0.200 | 0.200 | 0.250 | 0.233 |
| fused top 6 | 300 | 0.367 | 0.400 | 0.417 | 0.433 |
| fused top 6 | 600 | 0.333 | 0.383 | 0.333 | 0.350 |
| fused top 6 | 900 | 0.233 | 0.250 | 0.283 | 0.317 |

What it shows:
- **Selection.** Gist attention finds every supporting paragraph 1.8 times as often as BGE at 300 paragraphs (0.567 against 0.317) and leads by 0.12 to 0.13 at 600 and 900. The gist adapter was trained on MuSiQue labels and BGE was not. Recall@6 is higher too. This is the cleanest result so far.
- **Fusion.** No gain over gist alone at 300 and 600 (+0.03 at 900, noise), and the fused picks read worse than gist picks at 300. Dropped.
- **Sparse reading.** Dropping unrelated gists helps a little for gold paragraphs (M0 is +0.03, +0.08, +0.03 over the ordinary read) and for fused picks, and does nothing for gist top 6. Dilution explains perhaps a third of the reader gap. Gold at M0 is 0.48 to 0.55 against 0.65 for plain reading.
- **Reader gap is not mainly position range.** At 20 paragraphs `selread4` with gold unfolded scored 0.539 EM, so most of the gap is present at short context.
- **Where the end-to-end loss comes from.** At 900 paragraphs gist all@6 is 0.40 yet gist top 6 reads at 0.200 EM, while gist gold reads at 0.450. Both selection misses and the reader contribute.

### Code, zero-shot

`gist_code_zeroshot`: a synthetic repository where a question needs a chain of 2 to 4 calls across files. `selread5` and `full`, both trained on prose. 60 questions; corpora of 300, 900 and 1,500 functions (14k, 43k, 72k tokens).

| Arm, EM | 14k | 43k | 72k |
|---|---|---|---|
| gist gold | 0.983 | 0.983 | 0.950 |
| gist top 6 | 0.017 | 0.017 | 0.000 |
| rag gold | 1.000 | 1.000 | 1.000 |
| rag BM25, rag dense | 0.000 | 0.000 | 0.000 |
| full attention | 0.017 | n/a | n/a |

Recall@6 of the chain: gist 0.107 to 0.110, BM25 and BGE 0.361 (the entry function only). The median chain function scored 2 to 6% of the top gist score. Reading and rebuild transfer to code; selection does not. The task is too hard for full attention and a name-following script would probably solve it, so it is a poor benchmark.

### Other measurements, in the order they were run

- **Frozen model, no training.** Sentence-end tokens did not act as summary points in a frozen Qwen2.5-1.5B (planted-fact probe). Layers 0 and 1 attend locally, layers 2 to 26 are dominated by the sink. A trained gist model on a synthetic task reached 0.95 to 0.99 against 1.00 for full.
- **Selector from frozen gist states.** A bilinear head scored all@4 of 0.089, no better than BM25 (0.078 to 0.089).
- **Untrained gist attention as a selector.** all@4 of 0.006, near random. With raw keys visible the same adapter reached 0.29, so the signal needs training under the gist mask.
- **Reading late costs accuracy.** With gold paragraphs, EM fell from 0.589 (raw from layer 1) to 0.383 (layer 16) and 0.256 (layer 20) for an adapter trained for layer 1. Training for it gave 0.450 and 0.411 at layer 16; moving the start to layer 1 with the two-pass design gave 0.494.
- **Chain of thought, one hop at a time.** Template built from MuSiQue's decomposition. Per-hop selection from the gold sentence was good (top 2 for 0.907 of steps, BM25 0.828). Answers were not: 0.300 (raw from layer 16) and 0.339 (two passes, raw from layer 1) with selected paragraphs, against 0.428 for the one-shot reader. A diagnostic that fed the gold chain up to each step scored a single step at 0.615 EM with the gold paragraph, and the free-running chain collapses at 3 and 4 hops, so errors compound. Dropped for now.
- **Released GSA weights (Llama-3.2-1B, chunk 16).** Exact-match scoring read 0.000 because the model answers in full sentences. Sub-span match gave 0.028 gist-only, 0.122 selective, 0.128 with 4x unfolding. Unfolding helped about 4x, but the model is too weak to separate designs.

## What is working

1. The cache design is exact and small: gists plus layer 0 hold about 7% of the KV, measured at 78k tokens, and rebuilt paragraphs match the full computation.
2. Selection from gist attention alone beats BM25 by a wide margin on multi-hop questions at 20 candidates (all@6 0.78 against 0.13) and out to 700 (0.45 against 0.10), and training on longer contexts improved it at every size. It also beats BGE: all@6 0.567 against 0.317 at 300 paragraphs, 0.433 against 0.300 at 600 and 0.400 against 0.283 at 900.
3. The whole pipeline matches full attention within noise at 17k and 34k tokens and at 69k (EM 0.28 to 0.42 against 0.30 to 0.38), and beats BM25 selection with the same reader. Against BGE retrieval it ties at 34k and 69k and loses at 103k.
4. Prefill is 1.5x to 2.9x faster than full attention at 17k to 69k, with peak memory 2.8 to 4.1 GiB against 4.9 to 11.1 GiB.
5. Reading raw from layer 1 matters; reading from layer 16 costs about 0.08 EM.
6. Layer 0 can be a 256-token window with no retraining and the cache measured 3.7% of full KV at 34k to 103k. The accuracy cost at long context is within noise except one cell (gist top 6 at 34k).

## Limits and open problems

- **Selection still degrades with scale.** all@6 is 0.45 at 700 paragraphs and 4-hop all@6 is 0.15. Pooling and head choice did not help, and training on longer contexts helped modestly.
- **Per-question latency.** With the batched rebuild a gist answer takes about 1.1 to 1.2 s against about 0.9 s for BGE plus reader, so prefill and memory are better and per-question time is not. Rebuild is 0.46 s of it and decode 0.45 s for 4 tokens.
- **Reader gap.** Gold paragraphs read inside the gist context score 0.45 to 0.48 EM against 0.65 read alone, which costs more than selection does. Sparse reading recovers 0.03 to 0.08 of it and fusion with BGE none. The gap is already there at 20 paragraphs, so it probably sits in the gist reader and adapter, not in long positions. Untested.
- **Accuracy at 69k.** Every arm falls, including full attention. The adapters never trained beyond 9k tokens.
- **Baselines.** BGE is now in. A tuned full-attention baseline (FlashAttention is not available on a T4) and multi-step retrieval are missing.
- **Small evaluation sets.** 60 questions at long context, 180 at short context. 4-hop has 20 and 60 questions.
- **Code is untested.** Lines are shorter (8 to 12 tokens against about 27), so the cache keeps roughly 12 to 16% of the KV. The baseline to beat is BM25 plus embeddings on identifiers, which is much stronger on code than BM25 was on MuSiQue. The natural unfold unit is a function or class.
- **Gist staleness.** Each gist attends all earlier gists, so editing a line changes every later gist. Append-only text is fine. Edited files would need per-file gists.
- **Very long lines.** A line is one gist. A long list or table (one line of 285 tokens appeared) is squeezed into a single token and may not be found.
- **Metric.** EM understates quality. F1 is shown alongside it.
- **Decode is unmeasured.** Every speed number is prefill or per-question wall time on dense masks and a stock attention path. There is no sparse kernel.

## Estimates not yet measured

Llama-3.2-3B: 28 layers, 8 KV heads of dimension 128, fp16, so 112 KB of KV per token. The earlier table of estimated decode and prefill speedups at 32k to 1M tokens is superseded by the measured prefill numbers above. Still unmeasured: decode speed, behaviour beyond 78k tokens, and anything on code. At 1M tokens the gist cache would be about 7% of 120 GB, or about 8.5 GB for prose, which would fit on a T4 next to the 4-bit weights, though nothing beyond 78k tokens has been run. A T4 holds about 100k tokens of full KV against roughly 1M tokens of prose gist KV.

## Comparison with published MuSiQue numbers

Our full-attention model scores EM 0.483 and F1 0.582 on 180 dev questions; gist with 6 paragraphs selected scores EM 0.417 and F1 0.495 at short context. Published, answerable dev set (from the MuSiQue paper and the SeqGraph paper): End2End 42.3 F1, Select+Answer 47.3, Step Execution + Select+Answer 49.8, FiD-Large 36.0 EM / 46.7 F1, PATH-FiD-Large 42.3 / 53.9, SeqGraph-Large 46.0 / 56.9, human 78.0 F1. This is not a like-for-like ranking: our subset is balanced over 2, 3 and 4 hops and drops questions over 3,072 tokens, the sample is small, the published systems are older, and newer LLM systems report higher scores that I did not collect. The relevant comparison here is gist against full attention and against BM25 selection with the same reader.

## Notebooks (Drive folder `sonar_memory/gist_musique`)

| Notebook | Purpose |
|---|---|
| `sentence_end_probe` (not in this repository) | frozen-model probe of sentence-end tokens and layer attention |
| `gist_musique` | gist training arms (`full`, `gist`, window and no-LM variants, `oracle_read`, `oracle_prefill`) |
| `gist_selector`, `gist_attention_probe` | selector head on gist states; attention-as-selector probe |
| `gist_unfold_selected` (not in this repository) | end-to-end unfold with attention-selected paragraphs |
| `gsa_musique_eval` | released GSA 1B weights on MuSiQue |
| `gist_kv_recompute` | exactness test of KV rebuild |
| `gist_two_stage` | exact two-stage path, early selection, late reading |
| `gist_selector_reader` (rounds 1, 2), `_2pass` (round 3), `_round4` | selection and reading trained together |
| `gist_cot_chain`, `gist_cot_twopass`, `gist_cot_diagnostic` | chain-of-thought variants and the per-step diagnostic |
| `gist_layerwise_picks`, `gist_rerank_probe` | per-layer picks and re-ranking probes, no training |
| `gist_head_probe`, `gist_aggregation_probe` | head choice and paragraph pooling probes, no training |
| `gist_scale_test` | selection against candidate count with the streaming prefill |
| `gist_long_context` | round five: chunked prefill, training on 3k to 9k contexts, scale rerun, prefill timing |
| `gist_long_read` | whole pipeline against BM25 and full attention at 17k, 34k and 69k |
| `gist_layer0_probe` | where layer 0 attends and what a window costs, short contexts |
| `gist_long_read_window` | the long read test with layer 0 windowed to 256 tokens, zero-shot |
| `gist_window_round` | selection with and without the window; also holds a windowed training round, not used in the results above |
| `gist_vs_retriever` | gist against BGE, BM25 and full attention at 34k to 103k, windowed and evicted layer 0, batched rebuild |
| `gist_reader_fusion` | sparse reading and BGE plus gist score fusion, no training; results above |

Checkpoints are `{name}.ckpt` and results `{name}_*.csv` or `.json` in that folder; each training round starts from the previous checkpoint and takes a new name.

## Next steps

1. Write up the narrow claim: gist attention selects supporting paragraphs for multi-hop questions 1.4 to 1.8 times as often as off-the-shelf BGE at 3.7% of the KV cache, with the reader gap under limitations (`README.md`).
2. A code task, since MuSiQue shows retrieval matching gist end to end. Selection was trained on prose, so expect a training round on code.
3. Reader gap: train the reader with sparse views (M of 0 to 10, gold raw), starting from `selread5`. Cut per-question latency: cache rebuilt paragraphs across questions, and look at the decode loop (110 ms per token). Adapt the number of unfolded paragraphs to the score distribution: measure score over top score for each supporting paragraph first.
4. If per-layer picks are still of interest: train a selection loss on each layer, or let layers pick on the fly and rebuild chunk states lazily up to the layer that first picks them.
5. Test `MASK_FROM=0`, which removes the layer 0 floor and needs the adapter trained for it. The layer 0 window may make this unnecessary.

Code task design (step 2): synthetic cross-file lookups (find the definition of a symbol used in file Y), then two-hop call chains, always against BM25 and embedding retrieval.

## Related work

- GSA / Simplified Sparse Attention, arXiv 2604.20920: per-layer, per-head selection over gist keys, raw KV stored, trained with the plain next-token loss. Weights: `gist-sparse-attention/GSA-FT-Llama-3.2-1B-chunk16`.
- REFORM, arXiv 2506.01215: compress, select with early-layer states, recompute raw KV for the selected tokens. The closest published match to the two-pass design here.
- Activation Beacon, arXiv 2401.03462, and RCC, arXiv 2406.06110: compress and drop raw tokens, so neither can unfold.
- SepLLM: separator tokens as summary points, the source of the hybrid first layer and the windowed variant.
- Kwai Summary Attention V2: an indexer distilled from dense attention with a KL loss. Not tried here; selection was trained against labels instead.
- MuSiQue (arXiv 2108.00573) and SeqGraph (arXiv 2307.00335) for the published scores quoted above.
