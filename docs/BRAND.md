# Tokamak brand guidelines

![Tokamak — Deep Learning Compiler. From research to production.](../assets/brand/banner.svg)

Use these files for official Tokamak materials and other uses allowed by
the [Trademark Policy](TRADEMARK.md). Check that policy before distributing
a fork or using the artwork in another product.

## Choose an asset

| Use | Artwork | Recommended display width |
| --- | --- | --- |
| README or project page | [Banner](../assets/brand/banner.svg) | 800 px or wider |
| Dark background | [Color](../assets/brand/logo-on-dark.svg) or [single ink](../assets/brand/mono-on-dark.svg) | 600 px or wider |
| Light background | [Color](../assets/brand/logo-on-light.svg) or [single ink](../assets/brand/mono-on-light.svg) | 600 px or wider |
| Compact layout or avatar | [Symbol](../assets/brand/symbol.svg) or [transparent PNG](../assets/logo.png) | 48 px or wider |
| Windows executable | [Multi-resolution icon](../tkm.ico) | 16–256 px |

The horizontal logo pairs the Tokamak wordmark with **Deep Learning Compiler**.
**From research to production** is the banner tagline. In narrow layouts,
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

## Maintaining the Windows icon

Keep the small-size artwork in the ICO. The narrow gaps and center are
adjusted for legibility at Explorer sizes. Do not replace the ICO with a
single scaled PNG. [The resource script](../src/tkm.rc) embeds the root
`tkm.ico` into `tkm.exe`. From the repository root on Windows, run
`.\build.bat tkm` after updating the icon and check both small and large
views. Keep [the PNG](../assets/logo.png) available for the image examples
in the [CLI guide](CLI_GUIDE.md).
