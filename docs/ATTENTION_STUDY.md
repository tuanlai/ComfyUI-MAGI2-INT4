# MAGI-2 attention study

A log of what we tried to make attention faster in long videos, with what worked and what did not. Nothing here is a recommendation: to choose a mode, see [attention options](../ATTENTION.md). The sorted attention and the new kernel below are still in development and are not in the nodes yet.

## How it was measured

- RTX 5090, PyTorch 2.11 for CUDA 12.8, QTIP 2-bit experts. Queries, keys and values were saved from real generations and used again for every test.
- **Error:** relative L2 distance to exact attention, for the output of the layer. It is not the error of the video.
- **Time:** eight query heads unless a table says otherwise.
- Attention took about 24% of a step in two layers profiled at 79,000 tokens. A faster attention alone cannot halve the time of a video.

## Sorted attention

Sparse kernels read whole blocks of 64 keys for blocks of 64 queries. We sort queries and keys for every head, so that similar ones are neighbours. Each query block then reads its best key blocks exactly, and every other block as one summary. This is not a new method. It is close to [Spark-Attn](https://arxiv.org/abs/2611.24256), which groups similar tokens and summarizes the skipped blocks as seen from the mean query; its variant Spark-H3† also groups queries and keys separately. We took the sorting of both sides from [Mamad-Attn by mamad8c](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad). The kernels, including the sorting and the summaries, are those of [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen). Ours is the way they are combined and set up for MAGI-2.

All 64 heads of a layer, 78,992 tokens, one step of a 30 s video at 544×384 (the 75% stage of a 720×512 video):

| Layer | SageAttention | Sorted, reads 20% | Sorted, reads 40% | Mamad-Attn |
|---|---:|---:|---:|---:|
| 4 | 1.5% / 360 ms | 3.2% / 141 ms | 1.7% / 217 ms | 4.3% / 221 ms |
| 14 | 2.2% / 360 ms | 3.1% / 143 ms | 1.7% / 217 ms | 4.2% / 220 ms |
| 26 | 1.0% / 362 ms | 4.8% / 144 ms | 2.2% / 217 ms | 3.9% / 224 ms |
| 36 | 1.7% / 363 ms | 5.6% / 143 ms | 3.1% / 218 ms | 3.2% / 250 ms |

Mamad-Attn ran outside its own nodes, through a small adapter of ours, with the noise level set by hand and tokens from our generation. It chooses how much to read by itself (12 to 22% here). Take these numbers as a check of our work, not as a review of that project.

## What did not help

| Idea | Result |
|---|---|
| Single tokens on top of whole blocks, with the existing kernel | Worse: 5.2 to 7.0% instead of 3.5 to 5.8%. That mode summarizes the rest more coarsely |
| Single tokens together with a summary per row, in our kernel | 10% of the blocks + 2.5% single tokens: 5.9% in 15 ms. 20% of the blocks alone: 5.7% in 14 ms. Finding the tokens costs 4 to 5 ms |
| A different share of blocks for each head | Heads of a layer have similar errors, so there is little to gain |
| Smaller summaries (16 keys instead of 64) | Almost no change in the early layers |
| One correction matrix shared by a whole head | Worse in one of the three layers, no real change in the others |
| Choosing blocks better, in the early layers | No gain. Even a perfect choice leaves 7 to 9% when 10% is read: there the summaries are the limit |

## Better summaries

The kernel summarizes a block of keys as seen from the mean query of the **whole head**. Two changes make the summary closer to the truth:

1. **An anchor for each group of queries.** The mean key, mean value and mass of a block are taken as seen from the group. [GlanceAttn](https://arxiv.org/html/2612.08952) also summarizes per query group.
2. **A value that moves with the query.** Each key block keeps a few directions. The distance of a query from its anchor along them changes the block's mass (second order) and value (first order).

Simulation in PyTorch, three heads, one anchor for 1,024 queries:

| Layer, blocks read | Summary today | 4 directions | 8 directions | All directions (too slow) |
|---|---:|---:|---:|---:|
| Layer 3, 2.5% | 11.7% | 5.7% | 4.0% | 3.2% |
| Layer 12, 2.5% | 8.1% | 3.0% | 1.9% | 1.3% |
| Layer 33, 2.5% | 23.0% | 17.9% | 17.4% | 17.3% |

- One anchor for 1,024 queries is almost as good as one for 128, and much cheaper to prepare.
- Directions chosen for each key block are better than directions chosen for each group of queries: 4 of the first kind beat 8 of the second.
- The late layer gains little. Its loss comes from the choice of blocks.

## The new kernel, first measurement

An INT8 CUDA kernel with these summaries and 3 or 7 directions, plus a choice of blocks by estimated mass and value size. Eight heads, without the 1.1 to 1.8 ms of sorting:

| Layer, tokens | Today, reads 20% | 3 directions, reads 10% | 7 directions, reads 5% |
|---|---:|---:|---:|
| 3, 34,880 | 5.9% / 2.9 ms | 4.9% / 2.6 ms | 4.3% / 2.8 ms |
| 12, 34,880 | 3.7% / 3.0 ms | 5.1% / 2.6 ms | 8.0% / 2.8 ms |
| 3, 78,976 | 5.1% / 11.3 ms | 4.3% / 10.0 ms | 3.7% / 11.3 ms |
| 33, 78,976 | 5.8% / 11.5 ms | 6.5% / 10.0 ms | 11.6% / 11.2 ms |

**These times leave out the preparation of the summaries and the ranking of the blocks.** Both still run in PyTorch; the summaries alone take 16 to 89 ms, so today the new kernel is slower in practice. Even without them, the gain is real but small in the early layer, and there is none yet in the middle and late ones. The simulation was more optimistic because it used other heads: some heads are much harder than others.

A mistake worth knowing about: our first runs with the new ranking showed very low errors. The kernel was reading up to 65% of the blocks when we asked for 10%, because Comfy Kitchen compiles the use of outside scores only for older cards. We now count the blocks that are really read in every test.

## Sol-Attn2: attention in 4 bits

[Sol-Attn2](https://nvlabs.github.io/Sana/Sol-Attn2/) (NVIDIA, [paper](https://arxiv.org/abs/2612.45446), Apache 2.0) does the whole attention with 4-bit numbers on RTX 50 cards. We ran the RTX 5090 kernel of [pull request 650](https://github.com/NVlabs/Sana/pull/650) at commit `7e3a4df` on our saved tokens. Eight heads, error of the video queries only, sorting included where it is used:

| Layer, tokens | Sorted, INT8, reads 20% | Sorted, INT8, reads 40% | Sol-Attn2, reads all | Sol-Attn2, sorted |
|---|---:|---:|---:|---:|
| 3, 34,913 | 5.9% / 4.5 ms | 3.4% / 5.9 ms | 24.0% / 4.1 ms | 20.0% / 4.6 ms, reads 46% |
| 12, 34,913 | 3.6% / 4.4 ms | 1.8% / 5.9 ms | 36.0% / 4.1 ms | 24.1% / 4.7 ms, reads 48% |
| 3, 78,993 | 5.1% / 14.4 ms | 2.8% / 23.7 ms | 26.0% / 20.9 ms | 24.0% / 12.3 ms, reads 28% |
| 33, 78,993 | 5.7% / 14.4 ms | 2.5% / 23.7 ms | 18.6% / 21.1 ms | 27.9% / 10.4 ms, reads 22% |

- It is very fast: it reads **all** keys in about the time our kernel needs for 40%.
- On MAGI-2 the error is high even when it reads everything, so the loss comes from the 4-bit numbers and not from skipping. The paper tests other models, mainly MiniMax H3.
- We have not made a video with it. A 19 to 36% error in a layer is too much for us to use it as it is.

What we want to take from it: choosing, summarizing and reading in one pass (its preparation takes 0.5 ms), and 4 bits only for blocks of little weight, with INT8 for the important ones.

## Spark and our sorted attention, side by side

Same INT8 kernels, same saved tokens, eight heads. Average of nine samples (three with 34,913 tokens, six with 78,993), RTX 5090, everything included:

| Blocks read | Spark (one order) | Sorted (separate orders for queries and keys) |
|---|---:|---:|
| 10% | 9.6% / 6.4 ms | 8.4% / 8.0 ms |
| 20% | 6.1% / 9.4 ms | 5.0% / 11.1 ms |
| 40% | 3.2% / 16.2 ms | 2.5% / 18.1 ms |

Separate orders lower the error by 13 to 24% and cost about 1 to 2 ms more. This is an improvement inside the Spark family, not a new kind of attention: the Spark-Attn paper also describes separate partitions for queries and keys.

## Votes and moving summaries: good on paper, slower in practice

We combined two ideas: every query votes for the blocks it needs, as in [PARK](https://arxiv.org/abs/2609.38978), and summaries that move with the query (see above). In a PyTorch simulation without rounding, reading 20%, the error fell to between 1.6 and 2.8%, against 6.6 to 8.8% for Spark on the same samples.

Then we ran it in the INT8 kernel, with 3 directions, and counted sorting, summaries, votes and attention:

| Layer, tokens | Sorted, reads 20% | Sorted, reads 40% | New, 64 voters, reads 20% | New, 16 voters, reads 20% |
|---|---:|---:|---:|---:|
| 33, 34,880 | 6.7% / 4.7 ms | 3.0% / 6.1 ms | 4.6% / 9.1 ms | 5.6% / 8.5 ms |
| 3, 78,976 | 5.1% / 13.6 ms | 2.9% / 22.8 ms | 10.7% / 30.7 ms | 10.7% / 24.9 ms |
| 33, 78,976 | 5.8% / 13.5 ms | 2.6% / 22.5 ms | 3.8% / 30.4 ms | 4.8% / 24.8 ms |

**It loses.** Reading 40% with the simple kernel is both faster and more exact. The result for layer 3 is also worse than an earlier version of the same summaries, so this quick preparation has a fault or a limit we did not look for. Even without that, preparing the summaries (7 ms) and the votes (1.5 to 7 ms) costs more than it saves. We stopped here.

## Half the frame rate in the middle steps

[C2S](https://arxiv.org/abs/2612.10446) also lowers the resolution in time. We made steps 2 to 4 of 8 with half of the latent frames, for a 30 s video at 720×512. The total fell from 339 to 313 s, but the moving background became blurred and the palm trees doubled. Rejected. One video, one seed.

## Asking the model's own gates (work in progress)

MAGI-2 multiplies the output of each of its 64 attention heads by a gate, one number per token and head. The gates come from the input, so they are known **before** the attention runs. We measured them in a real clip:

- In most of the layers we looked at, 16 of the 64 heads hold 55 to 84% of the energy of the attention output.
- In several layers (3, 6, 18, 22) a quarter of all rows and heads could be dropped with an error of 0 to 6%.

So the heads now share one budget. The need of a head is its mean squared gate times the energy that its values have after the output projection. The part of the blocks that it reads grows with that need, and the average stays the same.

Error of the **layer's output** (after gates and projection), all 64 heads in the INT8 kernel, RTX 5090, sorting and budgets included:

| Layer, 138,272 tokens | Same budget, reads 20% | Gates, reads 20% | Same budget, reads 40% |
|---|---:|---:|---:|
| 3 | 3.0% / 335 ms | **1.6% / 361 ms** | 1.5% / 585 ms |
| 12 | 3.9% / 337 ms | 3.8% / 351 ms | 1.7% / 590 ms |
| 22 | 6.0% / 336 ms | **3.5% / 356 ms** | 2.5% / 580 ms |
| 33 | 4.0% / 335 ms | 3.6% / 353 ms | 2.1% / 585 ms |

It was never less exact at this size, and it costs 4 to 8% more time. The gain depends on the layer: large where the gates are unequal, almost none in layer 12.

This version gives every block of 64 queries its own number of key blocks, which needs a small change in the kernel. Giving one budget to each **head** works with the normal Comfy Kitchen kernel: heads with a similar need go into one call of 8. With 78,992 tokens, reading 20%:

| Layer | Same budget | Budget per head, normal kernel |
|---|---:|---:|
| 3 | 3.4% / 147 ms | 2.1% / 149 ms |
| 33 | 5.5% / 147 ms | 4.9% / 148 ms |

Budgets per head are not new. [HEART](https://arxiv.org/abs/2605.14513) and [Astra-Attn](https://arxiv.org/abs/2612.40216) also give each head its own, from a calibration or from a dense step. What we did not find in a first search is a method that takes the budget from the model's own output gates, which need neither. The data are from one prompt, and the comparison of whole videos is still running.

## Ideas that failed on the way

| Idea | Result |
|---|---|
| Fewer experts for easy tokens | 4 of 8 experts: 41 to 79% error in the routed output, and 26 to 53% on the easiest half of the tokens |
| Reuse the output of the experts from the last step | With 8 steps the output changes by 51 to 118% from one step to the next. Reusing only the easiest 30% of the tokens: 19 to 52% error |
| Reuse the attention plan (order and blocks) of the last step | Layer 33, reading 20%: 13.9% error, against 5.5% with a fresh plan |
| Take the plan from the small draft | 13 to 33% error, reading 20% |
| Summaries in several sizes (64, 16 and 4 tokens) | About the same error for the same cost as one size |

## Next

- Compare whole videos with the shared budget.
- See whether the layers can share a budget in the same way.
- Try three levels: important blocks in INT8, blocks of little weight in 4 bits, the rest as summaries.
- Lower the fixed cost of the kernel, which is about 4 ms at 79,000 tokens before most blocks are read.
- Compare whole videos. A low error in one layer does not prove a good video.
