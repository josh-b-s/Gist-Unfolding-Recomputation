# Finding supporting paragraphs with the attention on gist tokens

A small study of long-context recall on one T4, using Llama-3.2-3B and MuSiQue.

LoRA adapter weights: https://drive.google.com/drive/folders/1Wxw6baTRUgqaE35yQioMPH0tvl0obFU8?usp=drive_link

## Summary
I mask attention so that each line of a document is summarised by its newline token, the "gist". After reading the whole context once, the model keeps the gists and drops almost everything else. For a question, the attention on the gists picks paragraphs, and only those are rebuilt from text and read in full.

- **Selection works.** At 300 paragraphs the top 6 by gist attention held every supporting paragraph for 57% of questions, against 32% for a BGE retriever. The lead was 43% against 30% at 600 and 40% against 28% at 900.
- **Memory is small.** The cache was 3.7% of a full KV cache, and a 103k-token context peaked near 3 GiB of GPU memory.
- **End to end it does not win.** Answer accuracy tied retrieve-and-read at 34k and 69k tokens and lost at 103k.
- **It does not carry over to code** without training.

The idea is not new. [GSA](https://arxiv.org/abs/2604.20920) (also titled Simplified Sparse Attention) scores gist tokens and unfolds the best chunks, and [REFORM](https://arxiv.org/abs/2506.01215) compresses the cache and recomputes selected tokens. What I add is a set of measurements on multi-hop questions with a small model, including the parts that failed.

## Method
**Gist mask.** Every title and sentence is one line. A token attends to the first token, all earlier gists and its own line. The question attends to the first token, all gists and itself.

**Selection.** A paragraph's score is the attention its gists get from the question, averaged over all heads in layers 12 to 15. I trained this directly: cross-entropy between the scores and the labelled supporting paragraphs.

**Reading.** The chosen paragraphs are rebuilt from their text and read raw from layer 1. The rebuild is exact, because under the mask a chunk depends only on its own tokens and earlier gists.

**Layer 0** attends to the previous 256 tokens. This needed no retraining, and its keys and values can be recomputed from text instead of stored.

**Training.** A rank-16 LoRA on a 4-bit base, in five rounds on MuSiQue. The last round used contexts of 3k to 9k tokens.

## Selection
Share of questions with every supporting paragraph in the top 6. 60 questions per row, noise about ±0.06.

| Paragraphs | Tokens | gist | BGE |
|---|---|---|---|
| 300 | 34k | 0.567 | 0.317 |
| 600 | 69k | 0.433 | 0.300 |
| 900 | 103k | 0.400 | 0.283 |

On 3-hop questions at 300 paragraphs the figures were 0.75 and 0.20. On 4-hop questions both are poor (0.15 and 0.05).

This comparison favours my method in one important way. The gist model was trained on MuSiQue's supporting-paragraph labels. BGE (`bge-base-en-v1.5`) was used as released, with one query per question. A retriever fine-tuned on MuSiQue, or one that retrieves hop by hop, would likely close some of the gap.

## Answers
Exact-match score on the same questions.

| Paragraphs | gist, top 6 | gist, correct paragraphs | BGE + reader | correct paragraphs + reader | full attention |
|---|---|---|---|---|---|
| 300 | 0.400 | 0.483 | 0.383 | 0.650 | 0.417 |
| 600 | 0.383 | 0.467 | 0.367 | 0.650 | out of memory |
| 900 | 0.200 | 0.450 | 0.300 | 0.633 | out of memory |

The retrieve-and-read and full-attention columns use a second LoRA trained with ordinary attention.

The problem is visible in the two "correct paragraphs" columns. Given the right text, reading inside the gist context scores about 0.17 lower than reading the same text alone. That loses more than better selection gains. Hiding the unrelated gists from the question recovered only 0.03 to 0.08.

## Cost
- Prefill was 1.5 to 2.9 times faster than full attention between 17k and 69k tokens.
- A question took about 1.1 s, against 0.9 s for BGE retrieval.
- The full-attention baseline has no FlashAttention, which the T4 does not support.

## Code
I generated a repository in which answering means following a chain of 2 to 4 function calls, using the prose-trained weights unchanged.

- With the right functions unfolded, accuracy was 0.95 to 0.98 up to 72k tokens. Rebuilding and reading transfers to code.
- Gist selection found about 11% of the chain. BGE and BM25 found 36%, which is the entry function and nothing else.
- Full attention scored 0.02 at 14k tokens, so the task was too hard to compare methods end to end. A script that follows function names would probably solve it, which makes it a poor benchmark.

## Other things that did not help
| Tried | Result |
|---|---|
| Using only the best attention heads | no gain |
| Other ways of pooling gist scores per paragraph | no gain |
| Different picks per layer | no gain, higher cost |
| Re-ranking after reading | within noise |
| Chain of thought, one hop at a time | 0.34 against 0.43 one-shot |
| Fusing BGE and gist rankings | no gain over gist alone |

## Limits
- One model size and one dataset.
- 60 questions per size at long context.
- Extra paragraphs come from other questions, so they are easier distractors than a question's own.
- All accuracy numbers use exact match, which marks near-correct spans as wrong.

## Next
Close the reader gap, rerun selection on 180 questions, and compare against a retriever trained on the same labels.

## Repository

| Folder | Contents |
|---|---|
| `train/` | the chain of training runs that produces the `selread5` adapter |
| `eval/` | the measurements behind the tables above |
| `experiments/` | probes and ideas that did not make the pipeline |
| `results/` | per-question CSV and JSON files from the runs |
| `docs/experiments.md` | full notes, including failed attempts |

## Reproducing
The notebooks are written for a T4 on Google Colab. Each installs its own packages and reads and writes one Drive folder, set by `SAVE_DIR`. Adapter weights are not in this repository.

Train in this order. Each run starts from the adapter saved by the one before.

| Step | Notebook | Saves |
|---|---|---|
| 1 | `gist_musique` | `full`, `gist` |
| 2 | `gist_selector_reader` with `INIT="gist"`, `NAME="selread"`, `SKIP=1000` | `selread` |
| 3 | `gist_selector_reader` as committed | `selread2` |
| 4 | `gist_selector_reader_2pass` | `selread3` |
| 5 | `gist_selector_reader_round4` | `selread4` |
| 6 | `gist_long_context` | `selread5` |

The `eval/` notebooks need `full` and `selread5`. Run `gist_vs_retriever` before `gist_reader_fusion`, which reads its result files. Notebooks skip any arm whose result file already exists. To reuse the committed results, copy them into `SAVE_DIR` without the subfolders; to measure again, leave them out.

