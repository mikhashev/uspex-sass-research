# End-to-end decode check: analysis

MDE 1.0 % of decode time. r = 100 ln(t_X / t_Y), per block; estimate = median; interval from order statistics (sign test).

## Qwen3-0.6B-Q4_K_M.gguf

16 complete blocks

| contrast | estimate | interval | coverage | verdict |
|---|---:|---|---:|---|
| kernel: B against A | +0.025 | [-0.013, +0.112] | 0.9958 | NO EFFECT OF MDE OR MORE |
| rule: C against A | -6.457 | [-6.825, -6.408] | 0.9958 | FASTER |
| both: D against A (secondary) | -6.919 | [-7.078, -6.771] | 0.9787 | - |
| kernel under the new rule: D against C (secondary) | -0.445 | [-0.571, -0.276] | 0.9787 | - |
| rule under the new kernel: D against B (secondary) | -6.988 | [-7.135, -6.901] | 0.9787 | - |
| interaction: (D-C) - (B-A) (secondary) | -0.493 | [-0.666, -0.165] | 0.9787 | - |

| arm | decode ms | prefill ms | decode tok/s | time reduction vs A | speed-up vs A |
|---|---:|---:|---:|---:|---:|
| A | 1385.45 | 28.570 | 369.56 | - % | - % |
| B | 1387.01 | 28.590 | 369.14 | -0.113 % | -0.113 % |
| C | 1298.62 | 28.580 | 394.26 | +6.267 % | +6.686 % |
| D | 1294.12 | 28.570 | 395.63 | +6.591 % | +7.057 % |

Prefill control: B against A +0.000 [-0.210, +0.280]; C against A +0.053 [-0.106, +0.279]; D against A +0.000 [-0.176, +0.175]

Parity: B = A: equal (common prefix 128); D = C: equal (common prefix 128); C = A: equal (common prefix 128); D = B: equal (common prefix 128)

Block values r_j, primary: kernel: B against A: +0.021, +0.017, +0.258, +0.106, +0.029, +0.768, +0.004, -0.012, +0.001, -0.013, -0.242, +0.112, -0.013, +0.032, +0.039, +0.047; rule: C against A: -6.336, -6.507, -6.432, -7.036, -6.547, -6.280, -6.408, -6.419, -6.469, -6.469, -6.413, -6.413, -6.449, -6.825, -7.119, -6.466

## Qwen3-1.7B-Q4_K_M.gguf

16 complete blocks

| contrast | estimate | interval | coverage | verdict |
|---|---:|---|---:|---|
| kernel: B against A | -0.898 | [-1.082, -0.779] | 0.9958 | BELOW MDE |
| rule: C against A | -1.802 | [-1.935, -1.618] | 0.9958 | FASTER |
| both: D against A (secondary) | -2.365 | [-2.517, -2.288] | 0.9787 | - |
| kernel under the new rule: D against C (secondary) | -0.613 | [-0.680, -0.459] | 0.9787 | - |
| rule under the new kernel: D against B (secondary) | -1.481 | [-1.597, -1.379] | 0.9787 | - |
| interaction: (D-C) - (B-A) (secondary) | +0.350 | [+0.118, +0.491] | 0.9787 | - |

| arm | decode ms | prefill ms | decode tok/s | time reduction vs A | speed-up vs A |
|---|---:|---:|---:|---:|---:|
| A | 2495.49 | 76.550 | 205.17 | - % | - % |
| B | 2472.93 | 76.575 | 207.04 | +0.904 % | +0.912 % |
| C | 2450.39 | 76.555 | 208.95 | +1.808 % | +1.841 % |
| D | 2436.94 | 76.560 | 210.10 | +2.346 % | +2.403 % |

Prefill control: B against A +0.020 [-0.026, +0.052]; C against A -0.013 [-0.052, +0.026]; D against A +0.020 [-0.091, +0.052]

Parity: B = A: equal (common prefix 128); D = C: equal (common prefix 128); C = A: equal (common prefix 128); D = B: equal (common prefix 128)

Block values r_j, primary: kernel: B against A: -0.890, -0.829, -0.942, -0.976, -1.163, -0.944, -0.863, -0.779, -0.590, -1.171, -0.788, -1.082, -0.758, -0.906, -0.820, -0.914; rule: C against A: -1.745, -1.733, -1.758, -1.935, -1.754, -2.110, -1.845, -1.585, -1.483, -1.784, -1.966, -1.912, -1.896, -1.820, -1.618, -1.873

## Qwen3-4B-Q4_K_M.gguf

16 complete blocks

| contrast | estimate | interval | coverage | verdict |
|---|---:|---|---:|---|
| kernel: B against A | -0.650 | [-0.713, -0.588] | 0.9958 | BELOW MDE |
| rule: C against A | -0.535 | [-0.595, -0.455] | 0.9958 | BELOW MDE |
| both: D against A (secondary) | -1.157 | [-1.183, -1.131] | 0.9787 | - |
| kernel under the new rule: D against C (secondary) | -0.628 | [-0.645, -0.596] | 0.9787 | - |
| rule under the new kernel: D against B (secondary) | -0.503 | [-0.558, -0.461] | 0.9787 | - |
| interaction: (D-C) - (B-A) (secondary) | +0.047 | [-0.071, +0.089] | 0.9787 | - |

| arm | decode ms | prefill ms | decode tok/s | time reduction vs A | speed-up vs A |
|---|---:|---:|---:|---:|---:|
| A | 5049.86 | 183.025 | 101.39 | - % | - % |
| B | 5017.48 | 182.725 | 102.04 | +0.641 % | +0.646 % |
| C | 5024.10 | 182.985 | 101.91 | +0.510 % | +0.513 % |
| D | 4992.39 | 183.035 | 102.56 | +1.138 % | +1.151 % |

Prefill control: B against A -0.098 [-1.741, +0.055]; C against A +0.027 [-2.597, +1.575]; D against A -0.003 [-0.044, +1.909]

Parity: B = A: equal (common prefix 128); D = C: equal (common prefix 128); C = A: equal (common prefix 128); D = B: equal (common prefix 128)

Block values r_j, primary: kernel: B against A: -0.650, -0.654, -0.637, -0.600, -0.713, -0.574, -0.689, -0.717, -0.575, -0.717, -0.588, -0.639, -0.669, -0.608, -0.696, -0.650; rule: C against A: -0.528, -0.568, -0.487, -0.454, -0.506, -0.454, -0.563, -0.616, -0.455, -0.543, -0.456, -0.488, -0.655, -0.595, -0.564, -0.568

