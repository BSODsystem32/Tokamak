# Research Operators & Paper Credits

Tokamak implements and credits foundational and frontier neural network operators—both runtime-specialized anchors and **zero-CUDA formula-defined (`OP_USER_FLUID`) fused operators** automatically verified via 4th-order Richardson FP64 differentiation ($< 10^{-9}$) and GPU NVRTC checks.

Inspect all registered operators and citations from the CLI with `tkm list-ops --cited`, or browse and launch them directly in the interactive Formula Lab via `tkm studio`:

![Tokamak Studio Operator Registry](../assets/studio_registry.png)

---

## Formula-Defined Research Activations (`OP_USER_FLUID`, `src/tkm_registry.c`)

| Operator | Mode | Formula | Credit / Reference |
| :--- | :---: | :--- | :--- |
| **`Softplus`** | Fixed | $\ln(1 + e^x)$ (overflow-safe) | Dugas et al., NeurIPS 2000 |
| **`Snake`** | `alpha` | $x + \sin^2(\alpha x)/\alpha$ | Ziyin et al., NeurIPS 2020 ([arXiv:2006.08195](https://arxiv.org/abs/2006.08195)); Lee et al., ICLR 2023 BigVGAN ([arXiv:2206.04658](https://arxiv.org/abs/2206.04658)) |
| **`CELU`** | `alpha` | $\max(x, 0) + \alpha(e^{\min(x,0)/\alpha} - 1)$ | Barron, 2017 ([arXiv:1704.07483](https://arxiv.org/abs/1704.07483)) |
| **`SELU`** | Fixed | $\lambda(\max(x,0) + \alpha(e^{\min(x,0)} - 1))$ | Klambauer et al., NeurIPS 2017 ([arXiv:1706.02515](https://arxiv.org/abs/1706.02515)) |
| **`QuickGELU`** | `beta=1.702` | $x \cdot \sigma(\beta x)$ | Hendrycks & Gimpel, 2016 ([arXiv:1606.08415](https://arxiv.org/abs/1606.08415)); Radford et al., ICML 2021 CLIP ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020)) |
| **`GELUExact`** | Fixed | $\frac{1}{2}x(1 + \text{erf}(x/\sqrt{2}))$ | Hendrycks & Gimpel, 2016 ([arXiv:1606.08415](https://arxiv.org/abs/1606.08415)) |
| **`StarReLU`** | Fixed | $\frac{2}{\sqrt{5}}\max(x,0)^2 - \frac{1}{\sqrt{5}}$ | Yu et al., IEEE TPAMI 2023 MetaFormer ([arXiv:2210.13452](https://arxiv.org/abs/2210.13452)) |
| **`TeLU`** | Fixed | $x \cdot \tanh(e^x)$ | Fernandez & Mali, 2024 ([arXiv:2412.20269](https://arxiv.org/abs/2412.20269)) |
| **`Smish`** | Fixed | $x \cdot \tanh(\ln(1 + \sigma(x)))$ | Wang et al., Electronics 2022 |
| **`Serf`** | Fixed | $x \cdot \text{erf}(\text{softplus}(x))$ | Nag et al., IEEE WACV 2023 ([arXiv:2108.09598](https://arxiv.org/abs/2108.09598)) |
| **`Logish`** | Fixed | $x \cdot \ln(1 + \sigma(x))$ | Zhu et al., 2021 ([arXiv:2102.07850](https://arxiv.org/abs/2102.07850)) |
| **`ISRU`** | `alpha` | $x / \sqrt{1 + \alpha x^2}$ | Carlile et al., 2017 ([arXiv:1710.09967](https://arxiv.org/abs/1710.09967)) |
| **`ISRLU`** | `alpha` | $x$ ($x \ge 0$), $x / \sqrt{1 + \alpha x^2}$ ($x < 0$) | Carlile et al., 2017 ([arXiv:1710.09967](https://arxiv.org/abs/1710.09967)) |
| **`Softsign`** | Fixed | $x / (1 + \|x\|)$ | Bergstra et al., 2009; Glorot & Bengio, AISTATS 2010 |
| **`ArcTan`** / **`LogSigmoid`** | Fixed | $\arctan(x)$ / $\ln(\sigma(x))$ | Standard smooth bounded & overflow-safe log-sigmoid activations |
| **`SwishW`** | **Learnable `w`** | $x \cdot \sigma(w_c x)$ | Ramachandran et al., 2017 ([arXiv:1710.05941](https://arxiv.org/abs/1710.05941)) |
| **`SirenW`** | **Learnable `w`** | $\sin(w_c x)$ | Sitzmann et al., NeurIPS 2020 SIREN ([arXiv:2006.09661](https://arxiv.org/abs/2006.09661)) |
| **`SnakeW`** | **Learnable `w`** | $x + e^{-w_c}\sin^2(e^{w_c} x)$ | Ziyin et al., NeurIPS 2020 ([arXiv:2006.08195](https://arxiv.org/abs/2006.08195)); Lee et al., ICLR 2023 BigVGAN ([arXiv:2206.04658](https://arxiv.org/abs/2206.04658)) |
| **`MishW`** | **Learnable `w`** | $x \cdot \tanh(\text{softplus}(w_c x))$ | Misra, BMVC 2020 ([arXiv:1908.08681](https://arxiv.org/abs/1908.08681), learnable $\beta$) |
| **`ErfAct`** | **Learnable `w`** | $x \cdot \text{erf}(e^{w_c x})$ | Biswas et al., 2021 ([arXiv:2109.04386](https://arxiv.org/abs/2109.04386)) |
| **`PSerf`** | **Learnable `w`** | $x \cdot \text{erf}(\text{softplus}(w_c x))$ | Biswas et al., 2021 ([arXiv:2109.04386](https://arxiv.org/abs/2109.04386)) |

---

## Runtime-Specialized Research Operators

| Operator | Category | Credit / Reference |
| :--- | :---: | :--- |
| **`GQA`** | Anchor | Ainslie et al., EMNLP 2023 ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)); Dao et al., ICLR 2024 FlashAttention-2 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) |
| **`CrossGQA`** | Anchor | Vaswani et al., NeurIPS 2017 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)); Ainslie et al., EMNLP 2023 ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)) |
| **`GatedDeltaNet`** | Anchor | Yang et al., ICLR 2025 ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) |
| **`MoE`** | Anchor | Shazeer et al., ICLR 2017 ([arXiv:1701.06538](https://arxiv.org/abs/1701.06538)); Jiang et al., Mixtral ([arXiv:2401.04088](https://arxiv.org/abs/2401.04088)) |
| **`GroupNorm` / `AdaLN`** | Anchor | Wu & He, ECCV 2018 ([arXiv:1803.08494](https://arxiv.org/abs/1803.08494)); Peebles & Xie, ICCV 2023 DiT ([arXiv:2212.09748](https://arxiv.org/abs/2212.09748)) |
| **`RoPE`** | Fluid | Su et al., Neurocomputing 2024 RoFormer ([arXiv:2104.09864](https://arxiv.org/abs/2104.09864)) |
| **`DyT` / `LayerScale` / `SoftCap`** | Fluid | Zhu et al., CVPR 2025 ([arXiv:2503.10622](https://arxiv.org/abs/2503.10622)); Touvron et al., ICCV 2021 CaiT ([arXiv:2103.17239](https://arxiv.org/abs/2103.17239)); Gemma Team, 2024 ([arXiv:2408.00118](https://arxiv.org/abs/2408.00118)) |
| **`PReLU` / `Sin` / `CosGate` / `xATLU`** | Fluid | He et al., ICCV 2015 ([arXiv:1502.01852](https://arxiv.org/abs/1502.01852)); Sitzmann et al., NeurIPS 2020 ([arXiv:2006.09661](https://arxiv.org/abs/2006.09661)); Noel et al., 2021 GCU ([arXiv:2108.12943](https://arxiv.org/abs/2108.12943)); Chabal et al., 2025 |

---

## Adding Your Own Operator

You do not need to modify C/CUDA source files to experiment with new research operators:
- **Zero-recompile (recommended for research)**: Define formulas inline with `defop` in any `.tkm` file or interactively in `tkm studio` (Formula Lab) — Tokamak derives exact symbolic partial derivatives, applies DAG CSE, and fuses them into Attention, Epilogue, SSM, or PlasmaGroup kernels automatically.
- **Built-in registry contribution**: To contribute a permanent cited operator to `src/tkm_registry.c`, see [docs/CONTRIBUTING_OP.md](CONTRIBUTING_OP.md).
