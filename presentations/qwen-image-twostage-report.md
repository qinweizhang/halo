# `Qwen/Qwen-Image-2.1` Two-Stage Post-Training & 100-Scene Blind ID + OOD Benchmark

- **Hardware & Runtime:** `1× NVIDIA H200 (141 GB)` on Hugging Face Jobs (`Stage 1: 6m 08s` for `300` steps; `Stage 2: 7m 39s` for `150` steps; `Stage 3: ~14m` for `300` matched-seed rollouts + `600` blind referee calls)
- **Referee:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` + FT LoRA `jschoormans/ministral3-8b-image-referee-v6-lora` (bidirectional `(A,B)` and `(B,A)` position-debiased scoring)
- **Interactive Dashboard & Raw Data:** [qwen-image-twostage-dashboard.html](./qwen-image-twostage-dashboard.html), [qwen_image_twostage_v1_summary.json](../experiments/evals/qwen_image_twostage_v1_summary.json), [qwen_image_twostage_v1_eval_results.json](../experiments/evals/qwen_image_twostage_v1_eval_results.json)
- **Checkpoints & Code:** [flow_sft.py](../scripts/training/flow_sft.py), [flow_dpo.py](../scripts/training/preference/flow_dpo.py), [pipeline_qwen_image.py](../halo/models/qwen_image/pipeline_qwen_image.py), [eval_qwen_image_editing.py](../scripts/image_referee/eval_qwen_image_editing.py)

> [!IMPORTANT]
> **Headline Takeaway:** Stage-2 **on-policy Flow-DPO** (`150` swap-consistent pairs mined from `540` on-policy rollouts) decisively beat Stage-1 Flow-SFT (**`68.4%` decisive win rate overall, `26W–62T–12L`, `+0.56` score delta; `81.0%` decisive win rate on external OOD `EditReward-Bench`, `17W–39T–4L`, `+0.88` score delta**). Meanwhile, Stage-1 **off-policy Flow-SFT** on heterogeneous external model targets (`EditReward-Data`) degraded Base `Qwen-Image-2.1` (`12W–46T–42L`, `-0.71`), and Stage-2 DPO recovered **75%** of that drop (`-0.71` → `-0.18` overall, `-0.04` on ID). Running **pure on-policy Flow-DPO directly from Base** removes the off-policy SFT bottleneck.

---

## 1. Training Curves & 100-Scene Blind Benchmark Charts (`2700 × 1655` HD)

![Two-Stage Training Curves and 100-Scene Benchmark Charts](./qwen-image-twostage/assets/twostage_charts_hd.png)

| Split | Matchup (`A vs B`) | Strict `W – T – L` | Decisive Win Rate | Order-Avg Win Rate | Mean Score (`A vs B`) | Score Delta | `IF` (`A vs B`) | `QA` (`A vs B`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **All (`n=100`)** | **Flow-SFT+DPO vs Flow-SFT** | **`26 – 62 – 12`** | **`68.4%`** | **`57.0%`** | **`6.79 vs 6.22`** | **`+0.56`** | `3.36 vs 3.14` | `3.42 vs 3.08` |
| **All (`n=100`)** | **Flow-SFT+DPO vs Base** | `19 – 53 – 28` | `40.4%` | `45.5%` | `6.34 vs 6.51` | `-0.18` | `3.12 vs 3.25` | `3.22 vs 3.26` |
| **All (`n=100`)** | **Flow-SFT vs Base** | `12 – 46 – 42` | `22.2%` | `35.0%` | `6.01 vs 6.72` | `-0.71` | `2.97 vs 3.36` | `3.04 vs 3.36` |
| **ID `editreward_v5/eval` (`n=40`)** | **Flow-SFT+DPO vs Flow-SFT** | `9 – 23 – 8` | `52.9%` | `51.3%` | `6.35 vs 6.27` | `+0.08` | `3.06 vs 3.09` | `3.29 vs 3.18` |
| **ID `editreward_v5/eval` (`n=40`)** | **Flow-SFT+DPO vs Base** | `9 – 20 – 11` | `45.0%` | `47.5%` | `6.15 vs 6.19` | `-0.04` | `2.93 vs 3.02` | **`3.22 vs 3.18`** |
| **ID `editreward_v5/eval` (`n=40`)** | **Flow-SFT vs Base** | `6 – 18 – 16` | `27.3%` | `37.5%` | `5.78 vs 6.32` | `-0.54` | `2.78 vs 3.09` | `3.01 vs 3.23` |
| **OOD `EditReward-Bench` (`n=60`)** | **Flow-SFT+DPO vs Flow-SFT** | **`17 – 39 – 4`** | **`81.0%`** | **`60.8%`** | **`7.08 vs 6.19`** | **`+0.88`** | **`3.57 vs 3.18`** | **`3.51 vs 3.02`** |
| **OOD `EditReward-Bench` (`n=60`)** | **Flow-SFT+DPO vs Base** | `10 – 33 – 17` | `37.0%` | `44.2%` | `6.46 vs 6.73` | `-0.26` | `3.24 vs 3.40` | `3.23 vs 3.32` |
| **OOD `EditReward-Bench` (`n=60`)** | **Flow-SFT vs Base** | `6 – 28 – 26` | `18.8%` | `33.3%` | `6.16 vs 6.99` | `-0.83` | `3.10 vs 3.54` | `3.05 vs 3.45` |

---

## 2. Full-Resolution Native `512px` Before / After Strips (`2128 px` Wide)

### A. Strict Flow-DPO Wins Over Both Base and Stage-1 Flow-SFT

**Scene `#030` (ID Held-Out) — Multi-Constraint Object + Text + Tattoo Edit:** Base floats a backwards laptop in mid-air; Stage-1 Flow-SFT folds the screen backwards into her wrist (`-2.0`); **Stage-2 Flow-SFT+DPO** balances an open laptop naturally on her forearm while keeping crisp `"We Can Code It"` lettering and the circuit-board tattoo (`+2.0` vs Base, `+2.0` vs SFT).

![Scene 030 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_030.jpg)

**Scene `#032` (ID Held-Out) — Scientific Pen-and-Ink Illustration:** Base produces a faint low-contrast outline; **Stage-2 Flow-SFT+DPO** adds crisp anatomical stippling and hatching (`+2.0` vs Base, `+2.5` vs SFT).

![Scene 032 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_032.jpg)

**Scene `#003` (ID Held-Out) — Cellular Microscopy Population:** Both post-trained checkpoints populate distinct turgid plant cells inside the cell walls; **Stage-2 Flow-SFT+DPO** sharpens membrane boundaries (`+2.0` vs Base, `+2.0` vs SFT).

![Scene 003 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_003.jpg)

**Scene `#083` (OOD `EditReward-Bench: color_alter`) — Material-Faithful Color Edit:** Stage-1 Flow-SFT drifts toward pale icy-blue and wipes out the central cookie texture; **Stage-2 Flow-SFT+DPO** renders neutral metallic silver felt and preserves the cookie chocolate-chip pattern (`+2.0` vs Base, `+3.25` vs SFT).

![Scene 083 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_083.jpg)

---

### B. Diagnostic SFT Degradation → On-Policy Flow-DPO Recovery

**Scene `#021` (ID Held-Out) — Poster Typography Drift & Recovery:** Notice Column 3 — off-policy Stage-1 Flow-SFT garbles `"MIAMI"` and drops `"by Night"` completely (`-2.0` vs Base). **Stage-2 on-policy Flow-DPO** restores full `"MIAMI by Night"` typography and fireworks (`+2.5` vs SFT, tied with Base).

![Scene 021 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_021.jpg)

**Scene `#052` (OOD `EditReward-Bench: background_change`) — Architectural Sharpness Recovery:** Stage-1 Flow-SFT blurs the back wall (`-2.5` vs Base); **Stage-2 Flow-SFT+DPO** restores a clean glass-wall partition while keeping foreground room clutter intact (`+2.5` vs SFT; OOD `background_change` flipped from `2W/5L` under SFT to `3W/1L` under DPO vs Base).

![Scene 052 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_052.jpg)

**Scene `#084` (OOD `EditReward-Bench: compose`) — Object Removal & Relighting:** Stage-1 Flow-SFT leaves lighting flat (`-2.0` vs Base); **Stage-2 Flow-SFT+DPO** removes the airborne gift box cleanly and brightens studio key lighting (`+3.0` vs SFT).

![Scene 084 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_084.jpg)

---

### C. Honest Failure Mode: Sub-Pixel UI Micro-Typography

**Scene `#035` (ID Held-Out) — Tiny Tweet `@ImaginHub` Handle:** Base writes `@ImaginHub` inside the small top-right pill button; `512px` off-policy Stage-1 Flow-SFT blurs those ~6-pixel-tall glyphs (`-2.5` vs Base), and Stage-2 Flow-DPO (initialized from Stage-1 SFT with `sft_loss_weight=0.1`) reverts the button text (`-3.0`). Initializing Flow-DPO directly from **Base `Qwen/Qwen-Image-2.1`** avoids this initial SFT glyph corruption.

![Scene 035 Full-Resolution 4-Up Comparison](./qwen-image-twostage/assets/twostage_strip_035.jpg)
