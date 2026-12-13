# Stage B: the dispatch axis on host B (RTX 3060)

`bake_decode_matvec` in `llm.asm`'s `gpu_model.asm` (the same at `b7b1cfe` and `f7b06d2`) gives a Q4_K matvec to the 4-warp kernel while `M <= 5120` and to the 1-warp kernel above that. This is what the choice costs on the shapes the engine reaches for Qwen3, measured with `harness/q81_bench --shape` on the host and with the binary of `stage_b_host_b/`.

| file | command | content |
|---|---|---|
| `engine_shapes.json` | `python3 scripts/shape_sweep.py harness/build/q81_bench --shapes <list> --seed 1` | the nine table shapes, and the QKV, O, Down and `lm_head` shapes of six Qwen3 models |
| `crossover.json` | the same, over the grid below | `K` from 1024 to 5120 against `M` from 512 to 32768 |

Medians of 5 runs x 6 rounds x 2 slots, 32 chained launches per sample, `--seed 1`. `llm.asm` was not touched.

## Which projections reach the two kernels

- Per layer three matvecs go through `bake_decode_matvec`. QKV (`.dec_qkv_disp`): one call with `M = Q_DIM + 2 * KV_DIM` when Q, K and V share a quant class, otherwise Q and K in one call with `M = Q_DIM + KV_DIM` and V in another. O: `M = dim`, `K = Q_DIM`, `add_res = 1`. Down: `M = dim`, `K = hidden`, `add_res = 1`.
- Gate and Up do not. When both are Q4_K they go to `k_matvec_swiglu_q4_k_q8_1`, one launch for the two matvecs and the activation. The two kernels see them one at a time, with `M = hidden`, only through `.dec_ffn_split`. So `12288x4096` and `17408x5120`, the Gate/Up of the 8B and 14B models in `STAGE_A_FEASIBILITY.md`, are not on the usual decode path.
- `lm_head`: `M = vocab`, 151936, so always the 1-warp kernel.

## Per model

Every weight Q4_K, so Q, K and V share a class. `engine, faster` is the time under the engine's rule and with the faster kernel of each cell. The `lm_head` is 97 to 486 MB, more than the harness holds (80 MiB): each is timed as the largest prefix that fits and scaled by rows.

| model | dim | layers | QKV `M x K` | O | Down | per layer, us: engine, faster | `lm_head`, us, scaled | matvec and `lm_head` per token, us: engine, faster |
|---|---|---|---|---|---|---|---|---|
| 0.6B | 1024 | 28 | `4096x1024` 4w, 1w | `1024x2048` 4w, 1w | `1024x3072` 4w, 1w | 29.6, 23.3 | 244 | 1112, 935 (-15.9 %) |
| 1.7B | 2048 | 28 | `4096x2048` 4w, 1w | `2048x2048` 4w, 1w | `2048x6144` 4w | 55.6, 53.9 | 243 | 2122, 2075 (-2.2 %) |
| 4B | 2560 | 36 | `6144x2560` 1w | `2560x4096` 4w | `2560x9728` 4w | 101.4, 101.4 | 153 | 4359, 4359 (0.0 %) |
| 8B | 4096 | 36 | `6144x4096` 1w, 4w | `4096x4096` 4w | `4096x12288` 4w | 174.3, 173.6 | 244, 242 | 7407, 7369 (-0.5 %) |
| 14B | 5120 | 40 | `7168x5120` 1w, 4w | `5120x5120` 4w | `5120x17408` 4w | 284.9, 282.4 | 247, 242 | 12827, 12702 (-1.0 %) |
| 32B | 5120 | 64 | `10240x5120` 1w, 4w | `5120x8192` 4w | `5120x25600` 4w | 440.0, 435.9 | 247, 242 | 29586, 29299 (-1.0 %) |

A cell reads `shape` followed by the kernel the engine runs and, when it is not the faster one, the faster one.

## The crossover

`t(4w) / t(1w) - 1` in percent: positive, the 1-warp kernel is faster. Bold: the engine's pick is the slower kernel by 2 % or more.

| K \ M | 512 | 1024 | 1536 | 2048 | 2560 | 3072 | 4096 | 5120 | 6144 | 8192 | 12288 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | **+18.6** | **+39.2** | **+33.9** | **+44.9** | **+46.1** | **+46.2** | **+43.7** | **+50.3** | +54.1 | +59.5 | +66.8 | +70.1 | +74.5 |
| 2048 | **+8.6** | **+17.1** | **+3.9** | **+9.7** | **+5.1** | **+8.2** | **+9.2** | **+9.6** | +9.9 | +11.5 | +12.7 | +13.4 | +10.2 |
| 2560 | **+11.5** | **+17.6** | **+8.0** | **+15.3** | **+7.6** | **+12.5** | **+11.8** | **+11.2** | +11.5 | +11.3 | +12.1 | +12.5 | +10.2 |
| 3072 | **+5.8** | **+10.6** | +0.8 | **+4.9** | -0.9 | **+2.8** | **+2.3** | **+2.0** | +2.1 | +1.9 | +2.7 | +1.6 | +1.9 |
| 3584 | **+4.7** | **+14.3** | +1.6 | **+4.9** | -4.4 | **+2.2** | +0.3 | +0.3 | +0.6 | -0.3 | +0.8 | +0.4 | +0.3 |
| 4096 | -0.9 | **+8.9** | -3.8 | -0.2 | -6.2 | -2.4 | -2.5 | -2.3 | -1.8 | **-2.5** | -1.5 | -0.9 | -0.9 |
| 5120 | -1.6 | **+3.7** | -2.8 | -2.4 | -7.7 | -4.1 | -4.1 | -3.2 | **-3.5** | **-4.1** | **-2.5** | **-2.4** | - |

- Up to `K = 2560` the 1-warp kernel is faster at every `M`, by 4 to 74 %.
- From `K = 4096` the 4-warp kernel is faster from `M = 1536` up, by 0.2 to 8 %. At `M = 512` it leads by 1 to 2 %, at `M = 1024` the 1-warp kernel leads by 4 to 9 %.
- `K = 3072` and `3584` are within 5 % of each other from `M = 1536` up.
- `4w` while `K >= 4096 and M >= 1536`, `1w` otherwise, is 0.1 % behind the faster kernel on average over the 90 cells and 4.6 % at most (`2560x3584`). The engine's rule is 6.5 % behind on average and 50 % at most.

## What it means

- For the 8B, 14B and 32B models the engine is within 1 % of the per-cell best over QKV, O, Down and `lm_head`. The threshold costs 1.6 to 4.3 % on the fused QKV and nothing elsewhere. A search that takes the engine's baseline on `5120x25600` or `5120x17408` is not measuring dispatch.
- For the 0.6B model (`dim = 1024`) the threshold is on the wrong side for every projection: QKV `4096x1024` is 44 %, O `1024x2048` 17 % and Down `1024x3072` 10 % behind the 1-warp kernel. With V in another class Q and K go as `3072x1024`: 46 %. For the 1.7B model the loss is 2.2 %; for the 4B model none, or 8.5 % on Q and K (`5120x2560`) when V is in another class.
- The kernel the engine runs is at 94-95 % of peak after turnaround on six shapes of the table, and at 87.5 % on `5120x25600` (`stage_b_host_b/README.md`). That is the shape where a schedule has room.
- Changing the rule is a change to `gpu_model.asm`. None was made.
