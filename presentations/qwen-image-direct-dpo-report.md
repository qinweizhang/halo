# `Qwen/Qwen-Image-2.1` Direct On-Policy Flow-DPO vs Off-Policy SFT & Two-Stage Benchmark

- **Hardware & Runtime (`1× NVIDIA H200 141 GB`):** `260 × 4 = 1,040` batched multi-seed Base rollouts (`~16m`) → `224 / 260` (`86.2%`) bidirectional referee pairs at `margin ≥ 2.0` (`mean margin = 3.02`) → `180`-step rank-32 Direct `Base → Flow-DPO` (`~14m`) → `100`-scene blind bidirectional benchmark (`~13m`)
- **Referee:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` + FT LoRA `jschoormans/ministral3-8b-image-referee-v6-lora` (strict swap-invariant `(A,B)` & `(B,A)` judgments)
- **Raw Benchmark Metrics:** [qwen_image_direct_dpo_v2_summary.json](../experiments/evals/qwen_image_direct_dpo_v2_summary.json), [qwen_image_direct_dpo_v2_eval_results.json](../experiments/evals/qwen_image_direct_dpo_v2_eval_results.json), [qwen_image_direct_dpo_v1_summary.json](../experiments/evals/qwen_image_direct_dpo_v1_summary.json), [qwen-image-twostage-report.md](./qwen-image-twostage-report.md)
- **Code:** [hf_qwen_image_direct_dpo_entrypoint.sh](../scripts/image_referee/hf_qwen_image_direct_dpo_entrypoint.sh), [flow_matching.py](../halo/trainers/flow_matching.py), [pipeline_qwen_image.py](../halo/models/qwen_image/pipeline_qwen_image.py), [eval_qwen_image_editing.py](../scripts/image_referee/eval_qwen_image_editing.py)

> [!IMPORTANT]
> **Headline Result (`ft-hf`):** Skipping off-policy SFT and training **contrastive on-policy Flow-DPO directly from Base `Qwen/Qwen-Image-2.1`** (`lora_r=32`, `beta=500`, `sft_loss_weight=0.5`, `lr=4e-5` on `224` self-generated pairs) decisively beat pretrained Base `Qwen/Qwen-Image-2.1` across every split:
> - **All 100 Unseen Scenes (`200` verdicts):** **`22W – 71T – 7L` (`75.9%` decisive win rate, `93.0%` non-loss rate, `+0.51` score delta)** at `step 180`; **`19W – 75T – 6L` (`76.0%` decisive win rate, `94.0%` non-loss rate, `+0.54` score delta)** at `step 120`.
> - **Held-Out In-Domain (`n=40`):** **`10W – 29T – 1L` (`90.9%` decisive win rate, `97.5%` non-loss rate, `+0.54` score delta)** — the sole ID loss (`#037`) requested a `9:16` aspect-ratio resize inside a fixed `512×512` pipeline.
> - **External OOD `EditScore/EditReward-Bench` (`n=60`):** **`11W – 45T – 4L` (`73.3%` decisive win rate, `+0.61` score delta)** at `step 120` and **`12W – 42T – 6L` (`66.7%` decisive win rate, `+0.48` score delta)** at `step 180`.
> - **All 53 Unique Prompts (`n=53`):** **`14W – 37T – 2L` (`87.5%` decisive win rate, `96.2%` non-loss rate, `+0.52` score delta)**.

---

## 1. Complete 5-Run Post-Training Ablation & Benchmark Charts (`2760 × 1640` HD)

![Direct Base to Flow-DPO Ablation and 100-Scene Benchmark Charts](./qwen-image-direct-dpo/assets/direct_dpo_v2_charts_hd.png)

| Post-Training Run (All Evaluated vs **Base `Qwen/Qwen-Image-2.1`**) | Split | Strict `W – T – L` | Decisive Win Rate | Non-Loss Rate | Score Delta | `IF` (`A vs Base`) | `QA` (`A vs Base`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **1. Off-Policy Flow-SFT** (`EditReward-Data` foreign targets, `300` steps) | All (`n=100`) | `12 – 46 – 42` | `22.2%` | `58.0%` | `-0.71` | `2.97 vs 3.36` | `3.04 vs 3.36` |
| **2. Two-Stage Off-Policy SFT → On-Policy Flow-DPO** (`150` steps, `w_sft=0.1`) | All (`n=100`) | `19 – 53 – 28` | `40.4%` | `72.0%` | `-0.18` | `3.12 vs 3.25` | `3.22 vs 3.26` |
| **3. Over-Regularized Direct Flow-DPO v1** (`Base` rollouts, `w_sft=25.0`, `r=16`) | All (`n=100`) | `6 – 88 – 6` | `50.0%` | `94.0%` | `+0.01` | `3.31 vs 3.32` | `3.29 vs 3.27` |
| **4. Contrastive Direct Flow-DPO v2 (`step 120`, `w_sft=0.5`, `r=32`, `lr=4e-5`)** | **All (`n=100`)** | **`19 – 75 – 6`** | **`76.0%`** | **`94.0%`** | **`+0.54`** | **`3.42 vs 3.18`** | **`3.42 vs 3.13`** |
| **5. Contrastive Direct Flow-DPO v2 (`step 180`, `w_sft=0.5`, `r=32`, `lr=4e-5`)** | **All (`n=100`)** | **`22 – 71 – 7`** | **`75.9%`** | **`93.0%`** | **`+0.51`** | **`3.38 vs 3.13`** | **`3.36 vs 3.10`** |
| **Contrastive Direct Flow-DPO v2 (`step 180`)** | **Unique (`n=53`)** | **`14 – 37 – 2`** | **`87.5%`** | **`96.2%`** | **`+0.52`** | **`3.26 vs 3.01`** | **`3.36 vs 3.09`** |
| **Contrastive Direct Flow-DPO v2 (`step 180`)** | **ID (`n=40`)** | **`10 – 29 – 1`** | **`90.9%`** | **`97.5%`** | **`+0.54`** | **`3.19 vs 2.93`** | **`3.37 vs 3.09`** |
| **Contrastive Direct Flow-DPO v2 (`step 120`)** | **ID (`n=40`)** | **`8 – 30 – 2`** | **`80.0%`** | **`95.0%`** | **`+0.42`** | **`3.21 vs 2.99`** | **`3.37 vs 3.16`** |
| **Contrastive Direct Flow-DPO v2 (`step 120`)** | **OOD (`n=60`)** | **`11 – 45 – 4`** | **`73.3%`** | **`93.3%`** | **`+0.61`** | **`3.56 vs 3.30`** | **`3.45 vs 3.10`** |
| **Contrastive Direct Flow-DPO v2 (`step 180`)** | **OOD (`n=60`)** | **`12 – 42 – 6`** | **`66.7%`** | **`90.0%`** | **`+0.48`** | **`3.50 vs 3.27`** | **`3.35 vs 3.10`** |

---

## 2. Full-Resolution Native `512px` 5-Up Progression Strips (`2644 px` Wide)

Each strip shows all 5 stages side-by-side at matched RNG seeds: **`1. Control Source` → `2. Base Qwen-Image-2.1` → `3. Off-Policy Flow-SFT` → `4. Two-Stage SFT+DPO` → `5. Direct On-Policy Flow-DPO v2`**.

### A. Decisive Direct Flow-DPO v2 Wins Over Base, Off-Policy SFT, and Two-Stage

**Scene `#031` (ID Held-Out UI Layout & Text) — `"Add a third PDF file named 'Quantum Mechanics.pdf' to the list."`**
Base floats an oversized white PDF icon out of alignment (`col 2`); Off-Policy SFT and Two-Stage misplace the text into the left navigation pane (`-2.00`); **Direct Flow-DPO v2 (`col 5`)** inserts an aligned third file-explorer row `"Quantum Mechanics.pdf"` matching the native dark-mode UI (`+2.00` @ step 180, `+3.00` @ step 120).

![Scene 031 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_031.jpg)

**Scene `#002` (ID Held-Out Comic Illustration) — `"Replace the boat background with an alien spaceship cockpit, preserving character positions."`**
Off-Policy SFT and Two-Stage wipe out the `"THE NEXT MORNING..."` banner and tint the entire panel dark blue (`-2.50`); **Direct Flow-DPO v2 (`col 5`)** preserves the vintage comic header, speech bubble, and halftone linework while adding crisp cockpit instrumentation (`+2.50` vs Base, `+5.00` swing over SFT/Two-Stage).

![Scene 002 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_002.jpg)

**Scene `#080` (OOD `EditReward-Bench: material_alter`) — `"Craft the outerwear from lambskin leather."`**
Off-Policy SFT and Two-Stage scored `-1.82` and `-1.52` across OOD `material_alter`; here Base, SFT, and Two-Stage erase the red polo's embroidered chest emblem (`cols 2–4`), whereas **Direct Flow-DPO v2 (`col 5`)** renders natural lambskin leather grain while preserving the inner shirt collar and crest (`+4.50` vs Base).

![Scene 080 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_080.jpg)

**Scene `#052` (OOD `EditReward-Bench: background_change`) — `"Adjust the background to a glass wall."`**
Off-Policy SFT blurs the back wall and drops the bedside lamp (`-2.50`); **Direct Flow-DPO v2 (`col 5`)** installs a clean floor-to-ceiling glass partition while preserving the pink lamp shade and foreground desk clutter (`+3.75` @ step 180, `+4.50` @ step 120 vs Base).

![Scene 052 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_052.jpg)

**Scene `#083` (OOD `EditReward-Bench: color_alter`) — `"alter the color of doughnut to silver"`**
Off-Policy SFT drifts icy-blue and erases the central cookie (`col 3`); **Direct Flow-DPO v2 (`col 5`)** renders neutral metallic silver felt and sharp chocolate-chip cookie texture (`+2.50` @ step 180, `+3.25` @ step 120 vs Base).

![Scene 083 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_083.jpg)

---

### B. Native Typography Cure: Why Skipping Off-Policy SFT Matters

**Scene `#021` (ID Held-Out Poster Typography) — `"MIAMI by Night"` & Scene `#035` (ID Held-Out Micro-Text) — `"@ImaginHub"`**
Off-Policy SFT (`col 3`) corrupted `"MIAMI"` → `"MIAMH"` and blurred `@ImaginHub` into unreadable strokes; Two-Stage SFT+DPO (`col 4`) could not undo `@ImaginHub` (`"Bollow"`, `-3.00`). Training **Direct Flow-DPO v2 (`col 5`)** purely on `Qwen-Image-2.1`'s own rollouts keeps both `"MIAMI by Night"` and the ~6-pixel `@ImaginHub` pill text razor-sharp.

![Scene 021 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_021.jpg)

![Scene 035 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_035.jpg)

---

### C. Honest Limitations & Boundary Cases

1. **Fixed-Square `512×512` Aspect-Ratio Edits (`Scene #037`, the sole ID loss out of 40 scenes):** Prompt asks to *"Convert this image into 9:16 aspect ratio for Instagram story."* Because training and benchmark inference run at square `512×512` (`resolution=512`), none of the square outputs can change canvas aspect ratio (`-3.50`).
2. **VLM Referee Preference on `extract` Tasks:** On garment-cutout prompts (`EditReward-Bench: extract`), Base occasionally washes out the person's face toward white while post-trained checkpoints keep crisp subject fidelity (`QA`); the VLM referee favors sharp visual fidelity over strict alpha/white-background isolation, so `extract` remains a minor (`+0.15` to `+0.35`) rather than primary driver of Direct Flow-DPO v2's `+0.51` / `+0.54` overall gain.

![Scene 037 5-Up Honest Boundary Case](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_037.jpg)
