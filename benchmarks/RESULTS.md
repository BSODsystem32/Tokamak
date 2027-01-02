# Benchmark tables

Measured revision [6344a85ec1a3](runs/6344a85ec1a3/manifest.json). See the [measurement report](../docs/BENCHMARKS.md) for hardware, versions, limitations and interpretation.

The tables use [job records](runs/6344a85ec1a3/series.jsonl) and [paired observations](runs/6344a85ec1a3/pairs.jsonl). Run `python -B scripts/bench/publish.py` from the project root to verify the tables. Replace N in a job name with the repetition number starting at 1. A dash means the metric is absent or cannot be combined.

Single-revision observations show median [minimum, maximum] over complete runs in one power mode. Used counts show the number summarized out of the number planned. Excluded rows retain missing, failed or mode-ambiguous jobs in the denominator. The ranges are descriptive. Paired tables use separate controls and sign intervals.

## Collection status

Of 608 registered jobs, 595 completed collection and replay. Completion alone does not establish repeatability, numerical equivalence or a speed change.

| Job | State | Reason | Exit |
| --- | --- | --- | --- |
| cli | failed | missing-out-flag | 2 |
| smolgg-1-smolgg | blocked | official-model-http-401 | — |
| smolgg-2-smolgg | blocked | official-model-http-401 | — |
| smolgg-3-smolgg | blocked | official-model-http-401 | — |
| service-1-smolgg-sse1 | blocked | official-model-http-401 | — |
| service-2-smolgg-sse1 | blocked | official-model-http-401 | — |
| service-3-smolgg-sse1 | blocked | official-model-http-401 | — |
| service-1-smolgg-sse4 | blocked | official-model-http-401 | — |
| service-2-smolgg-sse4 | blocked | official-model-http-401 | — |
| service-3-smolgg-sse4 | blocked | official-model-http-401 | — |
| service-1-smolgg-sse8 | blocked | official-model-http-401 | — |
| service-2-smolgg-sse8 | blocked | official-model-http-401 | — |
| service-3-smolgg-sse8 | blocked | official-model-http-401 | — |

## CLI repeatability

Both sides used the same CLI executable. Their times measure repeatability on the four built-in networks. The separate training driver below has its own initialization and timing boundaries.

| Job | Network | Mode | Pairs | First ms/step | Second ms/step | Paired change (%) | Control |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cli-recovery | convnext | performance | 6 | 7.1058 | 7.1099 | +0.07% [-0.39, +1.59] | stable |
| cli-recovery | exotic-llama | performance | 6 | 36.785 | 36.757 | -0.05% [-1.85, +1.49] | stable |
| cli-recovery | resnet | performance | 6 | 5.5658 | 5.5848 | +0.47% [-1.60, +0.75] | stable |
| cli-recovery | siren | performance | 6 | 1.0871 | 1.0878 | +0.21% [-0.53, +0.82] | stable |

## Paired workloads

The two letters after f select engines, for example fBC compares B with C. Training API and pipeline times are per update. Decode is per decision after prefill. Prefill and generation cover one request each. Side medians are in microseconds. The percent change is the median of paired time changes with its sign interval. Interpret the decision before the numbers. Ineligible and incomparable series do not support speed claims.

| Job | Clock | Mode | Control | Pairs | First µs | Second µs | Paired change (%) | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fAB-hybrid16 | api | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-hybrid16 | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fBC-hybrid16 | api | performance | incomparable | 6 | — | — | — | incomparable |
| fBC-hybrid16 | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-moe16 | api | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-moe16 | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-moe32 | api | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-moe32 | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-llama32 | api | performance | unstable | 6 | — | — | — | unstable |
| fAB-llama32 | pipeline | performance | unstable | 6 | — | — | — | unstable |
| fAB-dit16 | api | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-dit16 | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-unet16 | api | performance | stable | 6 | 10342 | 10405 | +1.28% [-3.25, +7.96] | uncertain |
| fAB-unet16 | pipeline | performance | stable | 6 | 10344 | 10408 | +1.29% [-3.25, +7.96] | uncertain |
| fAB-cifar | api | performance | unstable | 6 | — | — | — | unstable |
| fAB-cifar | pipeline | performance | unstable | 6 | — | — | — | unstable |
| fAB-mnist | api | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-mnist | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fBC-mnist | api | performance | incomparable | 6 | — | — | — | incomparable |
| fBC-mnist | pipeline | performance | incomparable | 6 | — | — | — | incomparable |
| fAB-qwen-w4 | decode | performance | unstable | 6 | — | — | — | unstable |
| fAB-qwen-w4 | generation | performance | unstable | 6 | — | — | — | unstable |
| fAB-qwen-w4 | prefill | performance | unstable | 6 | — | — | — | unstable |
| fBC-qwen-w4 | decode | performance | unstable | 6 | — | — | — | unstable |
| fBC-qwen-w4 | generation | performance | unstable | 6 | — | — | — | unstable |
| fBC-qwen-w4 | prefill | performance | unstable | 6 | — | — | — | unstable |
| fAB-smol | decode | performance | unstable | 6 | — | — | — | unstable |
| fAB-smol | generation | performance | unstable | 6 | — | — | — | unstable |
| fAB-smol | prefill | performance | unstable | 6 | — | — | — | unstable |

## Paired kernels

Counts refer to distinct comparison keys. Each row has one family, criterion and prior cohort. A clear target reached the speed goal. A clear protected key met the regression limit. The other columns retain every undecided, missed, failed and unavailable outcome.

| Family | Cohort | Scope | Registered | clear | ineligible | uncertain | unstable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PR10 | missing | protected | 10 | 3 | 0 | 2 | 5 |
| PR10 | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR11a | missing | protected | 2 | 0 | 0 | 0 | 2 |
| PR11a | original-open | protected | 1 | 1 | 0 | 0 | 0 |
| PR11a | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR12 | missing | protected | 732 | 249 | 6 | 36 | 441 |
| PR12 | original-open | protected | 10 | 1 | 0 | 0 | 9 |
| PR12 | representative | target | 1 | 1 | 0 | 0 | 0 |
| PR13 | missing | protected | 77 | 0 | 0 | 0 | 77 |
| PR13 | original-open | target | 17 | 0 | 0 | 0 | 17 |
| PR13 | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR15 | missing | protected | 6 | 0 | 0 | 0 | 6 |
| PR15 | original-open | protected | 3 | 0 | 0 | 0 | 3 |
| PR15 | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR16 | missing | protected | 401 | 30 | 0 | 15 | 356 |
| PR16 | original-open | protected | 35 | 1 | 0 | 2 | 32 |
| PR16 | original-over | protected | 1 | 0 | 0 | 0 | 1 |
| PR16 | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR17 | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR18 | missing | protected | 492 | 135 | 0 | 30 | 327 |
| PR18 | representative | target | 1 | 0 | 0 | 0 | 1 |
| PR19 + PR11b | representative | target | 1 | 0 | 0 | 0 | 1 |

## Training and encoder inference

Training steps include the optimizer. The encoder measures forward calls only. Pipeline also includes data preparation where applicable. Tiny runs show the initial training phase. The public records retain separate resumed timings.

| Job | Mode | Used | API ms/step | Pipeline ms/step | Tiny ms/step | Final loss | Tiny final loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train-N-builtin-convnext | performance | 3/3 | 8.3082 [8.0033, 8.3641] | 8.3086 [8.0038, 8.3653] | — | 2.2517 [2.2517, 2.2517] | — |
| train-N-builtin-exotic-llama | performance | 3/3 | 42.593 [41.835, 43.948] | 42.594 [41.836, 43.948] | — | 2.5917 [2.5907, 2.597] | — |
| train-N-builtin-resnet | performance | 3/3 | 6.5345 [6.4331, 6.5605] | 6.5348 [6.4339, 6.5609] | — | 2.3034 [2.3034, 2.3034] | — |
| train-N-builtin-siren | performance | 3/3 | 1.5966 [1.5773, 1.6557] | 1.5967 [1.5775, 1.6558] | — | 2.2988 [2.2988, 2.2988] | — |
| train-N-cifar | performance | 3/3 | 1.9354 [1.9186, 2.2769] | 2.0734 [2.032, 2.4017] | — | 2.0953 [2.0953, 2.0954] | — |
| train-N-cifar-synthetic | performance | 3/3 | 1.9977 [1.9812, 2.0591] | 1.998 [1.9814, 2.0593] | — | 2.3127 [2.3125, 2.3127] | — |
| train-N-dit16 | performance | 3/3 | 6.1879 [6.1187, 6.1906] | 6.1883 [6.119, 6.1909] | — | 0.031115 [0.031114, 0.031117] | — |
| train-N-dit32 | performance | 3/3 | 9.5383 [9.511, 10.005] | 9.5387 [9.5114, 10.005] | — | 0.03504 [0.035036, 0.035046] | — |
| train-N-encoder | performance | 3/3 | 0.32846 [0.31646, 0.40442] | 0.32857 [0.3166, 0.40453] | — | — | — |
| train-N-exotic | performance | 3/3 | 8.7129 [8.3713, 8.7732] | 8.7133 [8.3718, 8.7736] | — | 2.5211 [2.5106, 2.5809] | — |
| train-N-hybrid16 | performance | 3/3 | 1.6478 [1.4824, 1.6835] | 1.6489 [1.4832, 1.6848] | — | 4.0099 [4.0072, 4.0106] | — |
| train-N-llama-corpus | performance | 3/3 | 2.1021 [2.053, 2.2183] | 2.1033 [2.0542, 2.2197] | — | 2.3656 [2.3656, 2.3657] | — |
| train-N-llama32 | performance | 3/3 | 4.7223 [4.6387, 4.9005] | 4.7268 [4.643, 4.9057] | — | 2.2685 [2.2684, 2.2685] | — |
| train-N-mnist | performance | 3/3 | 1.1281 [1.0919, 1.1419] | 1.1522 [1.1126, 1.1638] | — | 0.84284 [0.84157, 0.84301] | — |
| train-N-mnist-synthetic | performance | 3/3 | 1.1915 [1.1286, 1.2736] | 1.1916 [1.1287, 1.2738] | — | 2.309 [2.3089, 2.309] | — |
| train-N-moe16 | performance | 3/3 | 1.1655 [1.1636, 1.2843] | 1.1664 [1.1664, 1.2867] | — | 4.5324 [4.5312, 4.5325] | — |
| train-N-moe32 | performance | 3/3 | 1.6248 [1.494, 1.8036] | 1.6419 [1.4961, 1.8051] | — | 4.3013 [4.301, 4.3014] | — |
| train-N-qlora | performance | 3/3 | 0.64672 [0.50072, 0.67162] | 0.6472 [0.50102, 0.67185] | — | 5.526 [5.526, 5.526] | — |
| train-N-text | performance | 3/3 | — | — | 4.4762 [4.437, 4.4921] | — | 0.033425 [0.032837, 0.036427] |
| train-N-tiny | performance | 3/3 | — | — | 4.6425 [4.5418, 4.6633] | — | 0.11715 [0.10722, 0.12498] |
| train-N-unet16 | performance | 3/3 | 10.941 [10.854, 11.004] | 10.941 [10.855, 11.004] | — | 0.034929 [0.034929, 0.034999] | — |
| train-N-unet32 | performance | 3/3 | 19.81 [19.581, 20.172] | 19.81 [19.582, 20.173] | — | 0.033606 [0.033605, 0.033606] | — |

## Adapter training and alignment

Preparation, optimization and, where applicable, rollout are parts of the pipeline. Generated counts cover measured rollouts. Reload is checked separately.

| Job | Mode | Used | Pipeline ms/step | Prepare ms/step | Call ms/step | Rollout ms/step | Generated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| align-N-dpo | performance | 3/3 | 256.64 [255.58, 261.3] | 0.0191 [0.01813, 0.12946] | 256.62 [255.56, 261.17] | — | 0 [0, 0] |
| align-N-gguf | performance | 3/3 | 157.9 [154.68, 161.59] | 0.01717 [0.01708, 0.01808] | 157.88 [154.66, 161.57] | — | 0 [0, 0] |
| align-N-grpo | performance | 3/3 | 949.79 [946.65, 974.66] | 0.02653 [0.02633, 0.02818] | 949.76 [946.62, 974.64] | 402.23 [400.5, 410.87] | 483 [483, 483] |
| align-N-qlora | performance | 3/3 | 32.967 [32.892, 34.35] | 0.0179 [0.01576, 0.02235] | 32.948 [32.851, 34.329] | — | 0 [0, 0] |
| align-N-sft | performance | 3/3 | 53.379 [52.618, 54.719] | 0.01746 [0.0166, 0.02077] | 53.357 [52.597, 54.692] | — | 0 [0, 0] |
| align-N-simpo | performance | 3/3 | 204.59 [199.15, 206.32] | 0.02003 [0.01894, 0.02122] | 204.57 [199.12, 206.3] | — | 0 [0, 0] |
| align-N-synthetic | performance | 3/3 | 0.69636 [0.59781, 1.148] | 0.0007 [0.00059, 0.00093] | 0.69455 [0.59641, 1.1468] | — | 0 [0, 0] |
| align-N-vlm | performance | 3/3 | 30.36 [29.255, 33.533] | 0.08114 [0.06605, 0.08378] | 30.289 [29.166, 32.712] | — | 0 [0, 0] |
| align-N-vlmdpo | performance | 3/3 | 114.57 [111.61, 116.01] | 0.06276 [0.06068, 0.07143] | 114.5 [111.54, 115.93] | — | 0 [0, 0] |

## Language workloads

Forward, optimizer steps and generation use different denominators. The generation rate divides the output count by prefill plus decode. Decode excludes the first decision. Mean negative log likelihood (NLL) covers 16 fixed targets. Compare it only within the same model and tokenization.

| Job | Mode | Used | Forward ms/batch | API ms/step | Prefill ms | Decode ms/decision | Output tokens/s | NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| awq-N-awq | performance | 3/3 | — | — | 64.111 [62.846, 74.937] | 6.1772 [6.1215, 6.2375] | 150.17 [149.48, 151.06] | 0.34556 [0.34556, 0.34556] |
| gptq-N-gptq | performance | 3/3 | — | — | 66.635 [65.331, 73.31] | 6.172 [6.1631, 6.2799] | 149.33 [148.34, 150.7] | 0.3426 [0.3426, 0.3426] |
| language-N-forward-bf16 | performance | 3/3 | 3.5747 [3.4813, 3.6833] | — | — | — | — | 8.361 [8.361, 8.361] |
| language-N-forward-fp16 | performance | 3/3 | 3.4303 [3.3371, 3.5651] | — | — | — | — | 8.354 [8.354, 8.354] |
| language-N-forward-fp8_e4m3 | performance | 3/3 | 6.9662 [6.7681, 7.2487] | — | — | — | — | 8.5423 [8.5423, 8.5423] |
| language-N-forward-fp8_e5m2 | performance | 3/3 | 6.6087 [6.1605, 6.6158] | — | — | — | — | 8.5357 [8.5357, 8.5357] |
| language-N-forward-w4a16 | performance | 3/3 | 4.568 [4.3552, 4.5756] | — | — | — | — | 8.489 [8.489, 8.489] |
| language-N-forward-w8a16 | performance | 3/3 | 4.4888 [4.3048, 4.4996] | — | — | — | — | 8.5438 [8.5438, 8.5438] |
| language-N-gguf | performance | 3/3 | — | — | 30.004 [29.937, 31.227] | 3.319 [3.3, 3.3779] | 282.73 [278.87, 285.06] | 0.47162 [0.47162, 0.47162] |
| language-N-greedy | performance | 3/3 | — | — | 32.41 [31.567, 32.849] | 3.2561 [3.1622, 3.4521] | 260.02 [246.03, 265.14] | 0.72267 [0.72267, 0.72267] |
| language-N-json | performance | 3/3 | — | — | 14.739 [14.252, 14.863] | 3.4236 [3.392, 3.5787] | 242.09 [233.43, 245.66] | 0.68008 [0.68008, 0.68008] |
| language-N-lookup | performance | 3/3 | — | — | 31.142 [31.094, 31.313] | 6.6354 [6.0441, 7.0403] | 139.87 [132.6, 152.28] | 0.72267 [0.72267, 0.72267] |
| language-N-qwen25-fp16-fp16 | performance | 3/3 | — | — | 18.198 [17.485, 19.264] | 5.3458 [5.2202, 5.4012] | 183.8 [181.5, 187.91] | 0.49832 [0.49832, 0.49832] |
| language-N-qwen25-fp16-int4 | performance | 3/3 | — | — | 20.468 [19.47, 20.744] | 5.5514 [5.2999, 5.5997] | 176.67 [174.95, 184.48] | 0.4973 [0.4973, 0.4973] |
| language-N-qwen25-fp16-int8 | performance | 3/3 | — | — | 18.497 [17.86, 21.373] | 5.2605 [5.2247, 5.606] | 186.6 [175.23, 186.88] | 0.44761 [0.44761, 0.44761] |
| language-N-qwen25-w4a16-fp16 | performance | 3/3 | — | — | 30.577 [29.112, 31.017] | 3.2975 [3.1517, 3.3533] | 285.78 [280.16, 297.09] | 0.68008 [0.68008, 0.68008] |
| language-N-qwen25-w4a16-int4 | performance | 3/3 | — | — | 31.447 [31.208, 32.155] | 3.3797 [3.3234, 3.4773] | 278 [270.58, 281.79] | 0.72267 [0.72267, 0.72267] |
| language-N-qwen25-w4a16-int8 | performance | 3/3 | — | — | 31.397 [29.682, 32.014] | 3.3384 [3.2576, 3.4004] | 280.71 [276.31, 288.68] | 0.63422 [0.63422, 0.63422] |
| language-N-qwen25-w8a16-fp16 | performance | 3/3 | — | — | 28.334 [27.977, 28.669] | 3.8019 [3.6798, 3.9868] | 250.4 [239.26, 258.42] | 0.49811 [0.49811, 0.49811] |
| language-N-qwen25-w8a16-int4 | performance | 3/3 | — | — | 29.219 [29.196, 30.444] | 4.0405 [3.9747, 4.2002] | 236.01 [227, 239.7] | 0.55572 [0.55572, 0.55572] |
| language-N-qwen25-w8a16-int8 | performance | 3/3 | — | — | 28.521 [28.238, 28.586] | 3.9216 [3.7534, 4.1812] | 243.06 [228.76, 253.5] | 0.44806 [0.44806, 0.44806] |
| language-N-qwen3 | performance | 3/3 | — | — | 26.128 [25.953, 26.839] | 7.2978 [6.888, 7.7973] | 134.32 [125.85, 142.11] | 0.19449 [0.19449, 0.19449] |
| language-N-qwen3-w4-int4 | performance | 3/3 | — | — | 38.766 [33.72, 39.146] | 4.6414 [4.4748, 4.6463] | 205.19 [203.63, 210.85] | 0.46006 [0.46006, 0.46006] |
| language-N-qwen3-w4-int8 | performance | 3/3 | — | — | 35.397 [34.969, 36.349] | 4.5188 [4.3797, 5.2803] | 209.75 [181.31, 216.51] | 0.40815 [0.40815, 0.40815] |
| language-N-scale787-fp16 | performance | 3/3 | — | — | 15.186 [14.808, 19.892] | 7.8336 [7.5603, 8.2369] | 126.77 [120.61, 130.61] | 10.65 [10.65, 10.65] |
| language-N-scale787-w4-int4 | performance | 3/3 | — | — | 27.938 [27.878, 30.216] | 3.226 [3.1944, 3.2555] | 290.96 [290, 295.23] | 10.816 [10.816, 10.816] |
| language-N-scale787-w4-int8 | performance | 3/3 | — | — | 27.105 [26.304, 27.194] | 2.9834 [2.9409, 3.0108] | 315.2 [312.59, 320.16] | 10.946 [10.946, 10.946] |
| language-N-scale787-w4a16 | performance | 3/3 | — | — | 25.86 [25.607, 25.869] | 2.9513 [2.8789, 2.9546] | 319.66 [319.12, 326.96] | 10.938 [10.938, 10.938] |
| language-N-scale787-w8a16 | performance | 3/3 | — | — | 31.571 [31.482, 31.972] | 4.1482 [4.0358, 4.2401] | 229.27 [224.53, 235.07] | 10.466 [10.466, 10.466] |
| language-N-smol | performance | 3/3 | — | — | 11.139 [10.941, 11.636] | 2.8602 [2.7932, 3.0837] | 341.44 [317.8, 350.03] | 0.18439 [0.18439, 0.18439] |
| language-N-train-bf16 | performance | 3/3 | — | 48.989 [48.567, 50.364] | — | — | — | — |
| language-N-train-fp16 | performance | 3/3 | — | 50.221 [49.34, 51.169] | — | — | — | — |
| large-N-draft | performance | 3/3 | — | — | 88.838 [88.106, 97.991] | 10.914 [10.461, 12.054] | 78.564 [73.322, 82.686] | 0.35172 [0.35172, 0.35172] |
| large-N-large | performance | 3/3 | — | — | 67.707 [66.132, 68.361] | 6.1586 [5.9821, 6.3692] | 134.15 [131.33, 137.59] | 0.35172 [0.35172, 0.35172] |
| large-N-qwen15 | performance | 3/3 | — | — | 70.202 [67.058, 71.953] | 6.3939 [6.12, 6.6525] | 145.09 [139.61, 151.61] | 0.35172 [0.35172, 0.35172] |
| large-N-qwen15-fp16 | performance | 3/3 | — | — | 37.018 [36.366, 37.931] | 14.067 [13.898, 14.179] | 70.159 [69.677, 71.028] | 0.33173 [0.33173, 0.33173] |
| large-N-qwen15-int4 | performance | 3/3 | — | — | 74.82 [73.147, 75.818] | 6.6418 [6.4158, 6.7298] | 139.23 [137.96, 143.88] | 0.45353 [0.45353, 0.45353] |
| large-N-qwen15-int8 | performance | 3/3 | — | — | 73.475 [62.545, 75.725] | 6.2029 [6.1256, 6.3883] | 148.24 [144.67, 152.29] | 0.40252 [0.40252, 0.40252] |
| large-N-qwen15-w8a16 | performance | 3/3 | — | — | 91.304 [91.221, 95.294] | 8.2105 [8.1575, 8.2475] | 112.47 [112.41, 113.55] | 0.33092 [0.33092, 0.33092] |
| qwen17-N-qwen17 | performance | 3/3 | — | — | 62.228 [61.308, 76.422] | 7.6178 [7.4392, 7.9091] | 124.31 [118.42, 127.23] | 0.17079 [0.17079, 0.17079] |
| qwen17-N-qwen17-draft | performance | 3/3 | — | — | 94.981 [90.661, 107.59] | 10.599 [10.218, 11.13] | 84.39 [79.133, 86.635] | 0.1278 [0.1278, 0.1278] |
| qwen17-N-qwen17-greedy | performance | 3/3 | — | — | 74.749 [63.654, 75.439] | 7.748 [7.4516, 7.8784] | 114.29 [113.56, 117.6] | 0.1278 [0.1278, 0.1278] |
| qwen17-N-qwen17-int8 | performance | 3/3 | — | — | 73.933 [60.405, 75.979] | 7.6532 [7.6526, 7.7587] | 122.38 [120.6, 124] | 0.1278 [0.1278, 0.1278] |
| qwen17-N-qwen17-ngram | performance | 3/3 | — | — | 67.821 [62.096, 72.638] | 6.6071 [6.2181, 7.05] | 133.8 [125.01, 137.82] | 0.1278 [0.1278, 0.1278] |
| qwen17fp16-N-qwen17fp16 | performance | 3/3 | — | — | 43.428 [43.039, 44.241] | 16.522 [16.346, 16.598] | 59.776 [59.497, 60.372] | 0.1687 [0.1687, 0.1687] |
| qwen3gg-N-qwen3gg | performance | 3/3 | — | — | 37.404 [36.433, 38.003] | 5.0487 [5.0272, 5.1385] | 188.63 [185.35, 189.66] | 0.19107 [0.19107, 0.19107] |
| smolgg-N-smolgg | excluded (3) | 0/3 | — | — | — | — | — | — |

## Paged decode loop

Each step processes a batch. Rates use the recorded aggregate token count.

| Job | Mode | Used | Batch ms | Tokens/s | History | Pages |
| --- | --- | --- | --- | --- | --- | --- |
| paged-N-b1-0 | performance | 3/3 | 0.13059 [0.12757, 0.16012] | 7657.4 [6245.3, 7839] | 48 [48, 48] | 256 [256, 256] |
| paged-N-b1-1 | performance | 3/3 | 0.1491 [0.12816, 0.25414] | 6707 [3934.8, 7802.8] | 48 [48, 48] | 256 [256, 256] |
| paged-N-b4-0 | performance | 3/3 | 0.15966 [0.11844, 0.16212] | 25053 [24674, 33771] | 48 [48, 48] | 256 [256, 256] |
| paged-N-b4-1 | performance | 3/3 | 0.12991 [0.12552, 0.16516] | 30791 [24219, 31867] | 48 [48, 48] | 256 [256, 256] |
| paged-N-b8-0 | performance | 3/3 | 0.15096 [0.14747, 0.16115] | 52995 [49642, 54246] | 48 [48, 48] | 256 [256, 256] |
| paged-N-b8-1 | performance | 3/3 | 0.12842 [0.12708, 0.14107] | 62295 [56709, 62950] | 48 [48, 48] | 256 [256, 256] |

## HTTP service

The [request records](runs/6344a85ec1a3/requests.jsonl) omit prompts and identifiers. Each completed request uses a separate connection. Throughput uses total client wall time. Each latency percentile is computed within one run before summarizing across runs. Only streaming jobs expose first content at the client. p95 requires at least 20 completions and p99 requires at least 100.

| Job | Mode | Used | Requests | Tokens/s | Queue p50 ms | First content p50 ms | Client p95 ms | Client p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| service-N-serve1 | performance | 3/3 | 104 [104, 104] | 369.95 [369.5, 373.05] | 0.0675 [0.0647, 0.0692] | — | 104.78 [99.825, 105.21] | 128.61 [120.25, 149.02] |
| service-N-serve1-sse | performance | 3/3 | 104 [104, 104] | 344.77 [344.51, 348.92] | 0.0629 [0.0599, 0.0635] | 6.9565 [6.6441, 7.0143] | 110.63 [105.12, 112.34] | 128.59 [121.46, 159.99] |
| service-N-serve1-sse-var | performance | 3/3 | 104 [104, 104] | 238.13 [234.82, 240.9] | 0.0633 [0.062, 0.066] | 36.505 [36.24, 36.54] | 156.41 [151.49, 163.89] | 169.06 [166.62, 171.49] |
| service-N-serve4 | performance | 3/3 | 104 [104, 104] | 1109.6 [1074.4, 1128.9] | 0.065 [0.0638, 0.0688] | — | 132.95 [129.6, 196.1] | 159.46 [147.08, 202.84] |
| service-N-serve4-sse | performance | 3/3 | 104 [104, 104] | 965.93 [938.08, 966.21] | 0.2139 [0.1989, 0.2205] | 8.0218 [7.9176, 8.036] | 166.1 [157.78, 189.23] | 199.61 [182.76, 217.49] |
| service-N-serve4-sse-var | performance | 3/3 | 104 [104, 104] | 446.08 [440.58, 454.51] | 0.1599 [0.1461, 0.1706] | 123.52 [120.31, 124.11] | 314.23 [310.02, 342.09] | 325.3 [315.82, 347.19] |
| service-N-serve8 | performance | 3/3 | 104 [104, 104] | 1620.3 [1558.1, 1663.8] | 0.0672 [0.0615, 0.0672] | — | 185.08 [183.91, 295.84] | 206.4 [206, 321.8] |
| service-N-serve8-sse | performance | 3/3 | 104 [104, 104] | 1406.2 [1396.3, 1415.8] | 0.3214 [0.289, 0.3452] | 8.9332 [8.8154, 8.9646] | 213.03 [205.51, 223.13] | 245.52 [244.45, 255.04] |
| service-N-serve8-sse-var | performance | 3/3 | 104 [104, 104] | 559.03 [538.52, 560.09] | 0.2673 [0.2653, 0.2762] | 264.71 [260.53, 268.52] | 494.56 [487.56, 569.34] | 500.98 [492.76, 603.37] |
| service-N-smolgg-sse1 | excluded (3) | 0/3 | — | — | — | — | — | — |
| service-N-smolgg-sse4 | excluded (3) | 0/3 | — | — | — | — | — | — |
| service-N-smolgg-sse8 | excluded (3) | 0/3 | — | — | — | — | — | — |

## Media workloads

Speech and vision show request time. Speech word error rate (WER) is a fraction on one clip. Diffusion reports a generation batch and its per-image cost. Tiny model updates have a separate denominator.

| Job | Mode | Used | Request ms | WER | Update ms | Generate ms/batch | Generate ms/image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| media-N-cpu | performance | 3/3 | 253.67 [243.56, 260.81] | 0 [0, 0] | — | — | — |
| media-N-cpu-w4a16 | performance | 3/3 | 226.45 [222.85, 231.8] | 0 [0, 0] | — | — | — |
| media-N-cpu-w8a16 | performance | 3/3 | 233.07 [232.56, 234.46] | 0 [0, 0] | — | — | — |
| media-N-dit | performance | 3/3 | — | — | 1.3067 [1.2271, 1.3306] | 9.4539 [9.0891, 10.364] | 2.3635 [2.2723, 2.5909] |
| media-N-gpu | performance | 3/3 | 194.38 [184.9, 255.34] | 0 [0, 0] | — | — | — |
| media-N-gpu-w4a16 | performance | 3/3 | 172.93 [172.22, 180.63] | 0 [0, 0] | — | — | — |
| media-N-gpu-w8a16 | performance | 3/3 | 181.38 [176.97, 226.23] | 0 [0, 0] | — | — | — |
| media-N-split | performance | 3/3 | 117.24 [116.8, 125.11] | — | — | — | — |
| media-N-unet | performance | 3/3 | — | — | 1.3512 [1.318, 1.4435] | 10.528 [9.8404, 11.537] | 2.6319 [2.4601, 2.8843] |
| media-N-vision | performance | 3/3 | 63.492 [60.753, 64.344] | — | — | — | — |
| media-N-vision4 | performance | 3/3 | 46.769 [46.325, 47.391] | — | — | — | — |
| media-N-vision4cold | performance | 3/3 | 57.769 [56.163, 61.314] | — | — | — | — |
| media-N-vision8 | performance | 3/3 | 57.452 [55.915, 57.691] | — | — | — | — |
| media-N-voice4 | performance | 3/3 | 139.11 [129.95, 151.57] | 0 [0, 0] | — | — | — |
| media-N-voice8 | performance | 3/3 | 150.36 [145.29, 154.67] | 0 [0, 0] | — | — | — |
| media-N-warm-gpu | performance | 3/3 | 136.56 [136.09, 150.94] | 0 [0, 0] | — | — | — |
| sd-N-768tile-fp16 | performance | 3/3 | — | — | — | 1.5355e+05 [1.5316e+05, 1.5834e+05] | 1.5355e+05 [1.5316e+05, 1.5834e+05] |
| sd-N-768tile-w4a16 | performance | 3/3 | — | — | — | 1.4265e+05 [1.4206e+05, 1.4781e+05] | 1.4265e+05 [1.4206e+05, 1.4781e+05] |
| sd-N-resident-fp16 | performance | 3/3 | — | — | — | 20199 [19984, 20213] | 20199 [19984, 20213] |
| sd-N-resident-w4a16 | performance | 3/3 | — | — | — | 20366 [20297, 20899] | 20366 [20297, 20899] |
| sd-N-staged-fp16 | performance | 3/3 | — | — | — | 79164 [74515, 79404] | 79164 [74515, 79404] |
| sd-N-staged-w4a16 | performance | 3/3 | — | — | — | 70318 [69998, 73575] | 70318 [69998, 73575] |
| sd-N-warm-fp16 | performance | 3/3 | — | — | — | 19673 [19498, 19770] | 19673 [19498, 19770] |
| sd-N-warm-staged-w4 | performance | 3/3 | — | — | — | 68301 [67507, 73078] | 68301 [67507, 73078] |
| sd-N-warm-w4a16 | performance | 3/3 | — | — | — | 19739 [19704, 20119] | 19739 [19704, 20119] |

## Image checks

The reference is the first FP16 run of the same model, size, batch and step count, preferring no warmup and resident weights. The reference itself is omitted. Errors compare corresponding RGB channel values on the 0–255 scale. Tiny models train separately in every process. These differences do not measure perceptual quality.

| Job | Reference | Mean absolute | RMS | Max |
| --- | --- | --- | --- | --- |
| sd-1-staged-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-1-warm-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-1-resident-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-1-staged-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-1-warm-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-2-resident-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-2-staged-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-2-warm-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-2-resident-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-2-staged-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-2-warm-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-3-resident-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-3-staged-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-3-warm-fp16 | sd-1-resident-fp16 | 0 | 0 | 0 |
| sd-3-resident-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-3-staged-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-3-warm-w4a16 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-1-warm-staged-w4 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-2-warm-staged-w4 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-3-warm-staged-w4 | sd-1-resident-fp16 | 14.96 | 26.443 | 240 |
| sd-1-768tile-w4a16 | sd-1-768tile-fp16 | 17.262 | 23.953 | 239 |
| sd-2-768tile-fp16 | sd-1-768tile-fp16 | 0 | 0 | 0 |
| sd-2-768tile-w4a16 | sd-1-768tile-fp16 | 17.262 | 23.953 | 239 |
| sd-3-768tile-fp16 | sd-1-768tile-fp16 | 0 | 0 | 0 |
| sd-3-768tile-w4a16 | sd-1-768tile-fp16 | 17.262 | 23.953 | 239 |
| media-2-dit | media-1-dit | 0.6377 | 1.3039 | 13 |
| media-3-dit | media-1-dit | 1.0716 | 2.378 | 31 |
| media-2-unet | media-1-unet | 14.316 | 20.56 | 92 |
| media-3-unet | media-1-unet | 11.824 | 19.459 | 102 |

## Startup and restart

The first materialization in each process includes its own cache state. The ready time stops before the first execution. The last column reports the mean per steady step within each restart process.

| Job | Mode | Used | Cold ready ms | Restart ready ms | Edit ready ms | Restart first ms | Restart steady ms/step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| startup-N-basic | performance | 3/3 | 126.04 [116.53, 126.84] | 14.46 [14.376, 18.576] | 118.06 [110.52, 145.08] | 3.8127 [2.782, 5.7818] | 0.0747 [0.072366, 0.12536] |
| startup-N-fluid | performance | 3/3 | 3240.1 [2846.2, 3566.3] | 24.805 [23.513, 28.766] | 3230.5 [3004.9, 3325.5] | 165.31 [143.8, 175.54] | 0.19735 [0.17366, 0.20221] |
| startup-N-gdn | performance | 6/6 | 651.7 [597.91, 709.21] | 20.374 [17.868, 25.226] | 653.13 [590.03, 801.79] | 152.07 [145.1, 198.3] | 0.12956 [0.10427, 0.17327] |
| startup-N-hook | performance | 3/3 | 2446.4 [2319.9, 2560] | 24.942 [22.209, 26.381] | 2559.8 [2283.1, 2592.8] | 151.3 [146.87, 160.47] | 0.14201 [0.1163, 0.17039] |
| startup-N-mix | performance | 3/3 | 3037.3 [2777.5, 3067.4] | 24.312 [21.839, 26.644] | 3032.4 [2812.5, 3178.9] | 158.76 [141.28, 169.01] | 0.17605 [0.16975, 0.22439] |
| startup-N-norm | performance | 3/3 | 165.27 [157.44, 174.53] | 21.474 [18.583, 23.14] | 159.56 [159.51, 168.51] | 179.61 [148.18, 181.54] | 0.10653 [0.09067, 0.33735] |
| startup-N-state | performance | 3/3 | 3115.2 [3085.6, 3144.2] | 28.229 [25.148, 28.436] | 3169.1 [3122.1, 3248.1] | 162.08 [159.29, 197.55] | 0.22417 [0.20483, 0.4424] |

## Audit event measurements

Times are per launch, in milliseconds. Only compare alternatives for the same input and shape.

| Shape and path | Mode | Runs | Event ms |
| --- | --- | --- | --- |
| 480000x3000x128.mel | performance | 6 | 0.83758 [0.79453, 1.1352] |
| B2-S1024-H8-2-HD128-BF16.mma64-backward | performance | 6 | 1.2412 [1.2369, 1.2578] |
| B2-S1024-H8-2-HD128-BF16.mma64-forward | performance | 6 | 0.34811 [0.34708, 0.35041] |
| B2-S1024-H8-2-HD128-BF16.wmma-backward | performance | 6 | 4.0471 [4.0302, 4.5889] |
| B2-S1024-H8-2-HD128-BF16.wmma-forward | performance | 6 | 1.7574 [1.7486, 2.0248] |
| B2-S512-H12-4-HD128-FP16.mma64-backward | performance | 6 | 0.50977 [0.50775, 0.67805] |
| B2-S512-H12-4-HD128-FP16.mma64-forward | performance | 6 | 0.15184 [0.15105, 0.20388] |
| B2-S512-H12-4-HD128-FP16.wmma-backward | performance | 6 | 1.9172 [1.7683, 2.4719] |
| B2-S512-H12-4-HD128-FP16.wmma-forward | performance | 6 | 0.83402 [0.70241, 0.96077] |
| B2-S512-H12-4-HD64-FP16.mma64-backward | performance | 6 | 0.38118 [0.3236, 0.43823] |
| B2-S512-H12-4-HD64-FP16.mma64-forward | performance | 6 | 0.11372 [0.096717, 0.13046] |
| B2-S512-H12-4-HD64-FP16.wmma-backward | performance | 6 | 1.0539 [0.89196, 1.2198] |
| B2-S512-H12-4-HD64-FP16.wmma-forward | performance | 6 | 0.42993 [0.34857, 0.47631] |
| qw-1536x151936.half-warp | performance | 6 | 0.40447 [0.38375, 0.42973] |
| qw-1536x151936.quarter-warp | performance | 6 | 0.39205 [0.38476, 0.44477] |
| qw-896x151936.half-warp | performance | 6 | 0.24545 [0.2275, 0.2708] |
| qw-896x151936.quarter-warp | performance | 6 | 0.2366 [0.22646, 0.25137] |
| qw-896x9728.half-warp | performance | 6 | 0.033156 [0.024088, 0.37674] |
| qw-896x9728.quarter-warp | performance | 6 | 0.023181 [0.022042, 0.024525] |
| w128-4864x896.baseline | performance | 6 | 0.0096688 [0.0092848, 0.014401] |
| w128-4864x896.w128 | performance | 6 | 0.0090965 [0.0087552, 0.011861] |
| w128-8960x1536.baseline | performance | 6 | 0.027583 [0.027457, 0.031167] |
| w128-8960x1536.w128 | performance | 6 | 0.027622 [0.027391, 0.03043] |

## Local builds

One isolated build sequence. These durations include host work. CI runner seconds are a different measurement.

| Build | Mode | Seconds |
| --- | --- | --- |
| c | performance | 4.2201 |
| cuda | performance | 24.894 |
| full | performance | 67.09 |
| noop | performance | 3.1667 |
