# Tokamak brand guidelines

![Tokamak — Deep Learning Compiler. From research to production.](../assets/brand/banner.svg)

Use these files for official Tokamak materials and other uses allowed by
the [Trademark Policy](TRADEMARK.md). Check that policy before distributing
a fork or using the artwork in another product.

## Choose an asset

| Use | Artwork | Recommended display width |
| --- | --- | --- |
| README | [Technical banner](../assets/brand/technical.svg) | 800 px or wider |
| Project page | [Brand banner](../assets/brand/banner.svg) | 800 px or wider |
| Dark background | [Color](../assets/brand/logo-on-dark.svg) or [single ink](../assets/brand/mono-on-dark.svg) | 600 px or wider |
| Light background | [Color](../assets/brand/logo-on-light.svg) or [single ink](../assets/brand/mono-on-light.svg) | 600 px or wider |
| Compact layout or avatar | [Symbol](../assets/brand/symbol.svg) or [transparent PNG](../assets/logo.png) | 48 px or wider |
| Windows executable | [Multi-resolution icon](../tkm.ico) | 16–256 px |

The horizontal logo pairs the Tokamak wordmark with **Deep Learning Compiler**.
The README highlights **Pure C, CUDA, NVRTC**. The brand banner uses
**From research to production**. In narrow layouts,
use the symbol beside the name in live text if the subtitle becomes hard to read.
Write the name as **Tokamak** in prose and use `tkm` for the CLI command.

## Color and placement

| Color | Hex | Role |
| --- | --- | --- |
| Orange | `#FF5B0A` | Symbol and both A inserts |
| Amber | `#FFB20A` | Symbol highlights |
| Cream | `#FFFBF1` | Symbol center |
| Warm white | `#FFF9EC` | Light background or lettering on dark |
| Graphite | `#151923` | Dark background or lettering on light |

- Leave at least half the height of the capital T clear on all sides of
  the horizontal logo. For the standalone symbol, leave one sixth of its width.
- Keep the original proportions, spacing, and colors. Use the supplied
  single-ink versions for monochrome output. Avoid shadows, outlines,
  rotated marks, and busy backgrounds.
- The SVG lettering consists of paths. Supply alternative text such as
  "Tokamak — Deep Learning Compiler" when the image conveys the name.
  Use empty alt text for a decorative symbol beside the same visible name.

## Tool icons

The orange symbol identifies the CLI, Studio, and the GitHub Pages demo.
The other six icons are official tool variants. Keep each glyph with its
assigned colors so the tools remain distinguishable without color alone.
Use the primary logo for project-wide material.

| Tool | Artwork | Windows targets |
| --- | --- | --- |
| Core and Studio | [Orange core](../assets/brand/symbol.svg) | `tkm` |
| Audit | [Green check](../assets/brand/tools/audit.svg) | `tkm_audit` |
| Serve | [Blue server](../assets/brand/tools/serve.svg) | `tkm_serve` |
| Training | [Purple trend](../assets/brand/tools/train.svg) | `tiny_llm_train`, `tiny_diffusion_train`, `qlora_finetune`, `align_finetune` |
| Chat | [Coral dialogue](../assets/brand/tools/chat.svg) | `hf_llm_chat`, `hf_vlm_chat` |
| Speech recognition | [Cyan waveform](../assets/brand/tools/asr.svg) | `hf_whisper_asr` |
| SDK and examples | [Silver brackets](../assets/brand/tools/sdk.svg) | `sdk_minimal`, `mnist_idx`, `cifar10_bin`, `hf_diffusion` |

Both the DLL-linked and `_static` forms of each example use the same icon.
Studio embeds a 28 px symbol and 16 px and 32 px PNG favicons in its
[UI header](../src/tkm_studio_ui.h) to work offline. Keep these in sync with
the [Pages demo](studio/index.html) when changing the primary mark.

## Maintaining Windows icons

The [resource script](../src/tkm.rc) defaults to [tkm.ico](../tkm.ico).
The [Windows build](../scripts/build.ps1) selects the other ICOs from
[assets/brand/tools](../assets/brand/tools) by family. Keep the SVG and ICO
artwork together. The build consumes the ICO directly. Preserve all 19 sizes
from 16 through 256 px, including the small-size adjustments for legibility.

From a Windows developer shell with `rc.exe` on PATH, run the following
commands at the repository root after updating icons.

```powershell
.\build.bat all
.\scripts\check_windows_icons.ps1
```

The check decodes each icon, checks transparency and distinctness, and
looks for every frame in each expected executable. Inspect the smallest
icons on light and dark backgrounds as well. Keep [the PNG](../assets/logo.png)
available for the image examples in the [CLI guide](CLI_GUIDE.md).
