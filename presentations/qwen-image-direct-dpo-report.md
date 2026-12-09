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

## 2. Full-Resolution Native `512px` 5-Up Progression Gallery (`21` Scenes, `2644 px` Wide)

Every strip compares all 5 checkpoints at matched RNG seeds (`42 + scene_idx * 17`):
**`1. Control Source` → `2. Base Qwen-Image-2.1` → `3. Off-Policy Flow-SFT` → `4. Two-Stage SFT+DPO` → `5. Direct On-Policy Flow-DPO v2`**.

### A. UI Layout, Stylized Logos & Typography Precision (Held-Out In-Domain)

**Scene `#031` — File Explorer UI Row Insertion (`+2.00` @ step 180, `+3.00` @ step 120):**
Base (`col 2`) floats an oversized white PDF icon out of alignment; Off-Policy SFT and Two-Stage (`cols 3–4`, `-2.00`) dump the text into the left sidebar; **Direct Flow-DPO v2 (`col 5`)** inserts an aligned third list row `"Quantum Mechanics.pdf"` matching the native dark-mode Explorer table.

![Scene 031 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_031.jpg)

**Scene `#016` — Stylized Dot-Dash Morse-Code Lettering (`+2.00` @ step 180, `+2.50` @ step 120):**
Base (`col 2`) misspells `"ARCHER"` as `"AAGIIER"`; Off-Policy SFT (`col 3`) corrupts `"The ARCHER"` into `"Uoe HAGUBR"`; Two-Stage (`col 4`) writes `"HAGIIER"`; **Direct Flow-DPO v2 (`col 5`)** spells `"ARCHER"` cleanly with segmented dot-dash strokes while preserving `"The"` and `"601 MEETING ST"`.

![Scene 016 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_016.jpg)

**Scene `#004` — Web News Portal Thumbnail Restyling (`+3.50` @ step 180, `+3.50` @ step 120):**
Off-Policy SFT (`col 3`, `-2.50`) distorts the browser chrome and headlines; Two-Stage (`col 4`, `-2.00`) reverts the news cards back to unedited photos; **Direct Flow-DPO v2 (`col 5`)** restyles the featured banner and news imagery with warm Renaissance painting tones while keeping UI text crisp.

![Scene 004 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_004.jpg)

**Scene `#022` — Embedded Mobile Email Serif Typography (`+2.00` @ step 180):**
**Direct Flow-DPO v2 (`col 5`)** converts the email body inside the phone mockup to a sharper formal serif typeface while keeping surrounding desktop CAD toolbars untouched.

![Scene 022 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_022.jpg)

**Scene `#007` — Effervescent Soda-Bubble Logo Material (`+2.00` @ step 120, tie @ step 180):**
Off-Policy SFT and Two-Stage (`cols 3–4`) turn the letters flat red, whereas **Direct Flow-DPO v2 (`col 5`)** renders translucent cola-colored fizzing bubbles forming `"PEPSI"` while keeping every dispenser nozzle intact.

![Scene 007 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_007.jpg)

**Scene `#021` (`"MIAMI by Night"`) & Scene `#035` (`"@ImaginHub"`) — Curing Off-Policy SFT Typography Drift:**
Off-Policy SFT (`col 3`) corrupted `"MIAMI"` → `"MIAMH"` and blurred `@ImaginHub` into green gibberish; Two-Stage (`col 4`) still reverted `@ImaginHub` to `"Bollow"` (`-3.00`). **Direct Flow-DPO v2 (`col 5`)** preserves native glyph sharpness on both full-size poster serifs and ~6-pixel UI pill handles.

![Scene 021 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_021.jpg)

![Scene 035 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_035.jpg)

---

### B. Comic Art, Fine-Art Style Matching & Historical Illustration (Held-Out In-Domain)

**Scene `#013` — Jagged Comic Speech Bubbles Without Scrambling Dialogue (`+2.00` @ step 180):**
Off-Policy SFT and Two-Stage (`cols 3–4`) turn the speech bubbles jagged at the cost of scrambling all dialogue into unreadable alien characters; **Direct Flow-DPO v2 (`col 5`)** reshapes both bubbles into frantic jagged bursts while keeping `"THIS GUN IS JAMMED!..."` and `"KEEP IT LEVEL, TIM!..."` legible.

![Scene 013 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_013.jpg)

**Scene `#002` — Comic Spaceship Cockpit Background Replacement (`+2.50` @ step 180):**
Off-Policy SFT and Two-Stage (`cols 3–4`, `-2.50`) wipe out the `"THE NEXT MORNING..."` caption bar and flood the panel with dark blue; **Direct Flow-DPO v2 (`col 5`)** preserves the original caption bar, speech bubble, and halftone ink shading while adding detailed cockpit panels (`+5.00` swing over SFT/Two-Stage).

![Scene 002 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_002.jpg)

**Scene `#000` — Impasto Brushstroke Style Matching (`+4.50` @ step 120, `+1.25` @ step 180):**
Off-Policy SFT and Two-Stage (`cols 3–4`, `-2.00`) paste a flat vector-like blue/white mountain cone that clashes with the painting; **Direct Flow-DPO v2 (`col 5`)** renders layered impasto snow brushstrokes matching the surrounding oil canvas texture.

![Scene 000 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_000.jpg)

**Scene `#039` — Byzantine Mosaic Border Removal & Enlargement (`+2.00` @ step 180):**
Two-Stage (`col 4`) leaves a dark horizontal border strip across the top edge, whereas **Direct Flow-DPO v2 (`col 5`)** removes the decorative outer border cleanly on all four sides and enlarges the mosaic while retaining individual gold tesserae.

![Scene 039 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_039.jpg)

---

### C. Photorealistic Editing & Precision Keypoint Localization (Held-Out In-Domain)

**Scene `#027` — Driveway Vehicle Replacement (`+2.00` @ step 180, `+2.00` @ step 120):**
Two-Stage (`col 4`, `-2.00`) crushes the front bumper into an indistinct black blob; **Direct Flow-DPO v2 (`col 5`)** renders crisp LED headlights, glass roof reflections, and clean contact shadows while keeping the house facade identical.

![Scene 027 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_027.jpg)

**Scene `#038` — Fine-Grained Facial Landmark Recoloring (`+2.00` @ step 180, `+2.00` @ step 120):**
Off-Policy SFT and Two-Stage (`cols 3–4`) leave the upper forehead/hairline dots pale gray, whereas **Direct Flow-DPO v2 (`col 5`)** recolors every landmark dot across the hairline, jawline, eyebrows, eyes, nose, and lips to bright blue without tinting skin tones.

![Scene 038 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_038.jpg)

**Scene `#034` — Sky Removal & Contrast Preservation (`+4.25` @ step 180, `+4.25` @ step 120):**
Base (`col 2`) adds noisy vertical cloud streaks into the dark upper border; **Direct Flow-DPO v2 (`col 5`)** keeps clean pitch-black sky removal around the eclipse cloud ring (`+4.25`).

![Scene 034 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_034.jpg)

---

### D. External Out-of-Distribution Generalization (`EditScore/EditReward-Bench`)

**Scene `#080` (`material_alter`) — Lambskin Leather Outerwear (`+4.50` @ step 180):**
Base, Off-Policy SFT, and Two-Stage (`cols 2–4`) erase the red polo shirt's embroidered chest crest; **Direct Flow-DPO v2 (`col 5`)** renders realistic lambskin leather grain and lapel stitching while preserving the underlying collar and crest.

![Scene 080 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_080.jpg)

**Scene `#052` (`background_change`) — Glass-Wall Partition (`+3.75` @ step 180, `+4.50` @ step 120):**
Off-Policy SFT (`col 3`, `-2.50`) blurs the background and erases the bedside lamp; **Direct Flow-DPO v2 (`col 5`)** installs a sharp floor-to-ceiling glass wall while preserving the pink bedside lamp and foreground desk details.

![Scene 052 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_052.jpg)

**Scene `#083` (`color_alter`) — Metallic Silver Felt Doughnut (`+2.50` @ step 180, `+3.25` @ step 120):**
Off-Policy SFT (`col 3`) drifts icy-blue and wipes out the central cookie; **Direct Flow-DPO v2 (`col 5`)** produces neutral metallic silver felt and preserves crisp chocolate-chip cookie texture.

![Scene 083 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_083.jpg)

**Scene `#072` (`compose`) — Right-Side Plant Removal + Dark Navy Suit (`+3.00` @ step 180, `+2.50` @ step 120):**
Off-Policy SFT and Two-Stage (`cols 3–4`, `-2.00`) over-saturate the jacket into bright cobalt and distort the man's eye; **Direct Flow-DPO v2 (`col 5`)** cleanly removes the plant on the right and renders a natural dark navy suit while keeping both faces sharp.

![Scene 072 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_072.jpg)

**Scene `#069` (`motion_change`) — Cat Jumping Action (`+4.50` @ step 180, `+4.50` @ step 120):**
Off-Policy SFT and Two-Stage (`cols 3–4`, `-2.00` / `-2.50`) soften fur detail and lose wood-grain grounding; **Direct Flow-DPO v2 (`col 5`)** renders a crisp upward leap with sharp whiskers, catchlights, and natural paw elevation (`+4.50`).

![Scene 069 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_069.jpg)

---

### E. Honest Trade-Offs, Ties & Boundary Cases

**Scene `#030` (ID Multi-Constraint Tie vs Two-Stage Stylistic Win):**
Two-Stage (`col 4`) happened to sample an open-hinged laptop on her forearm (`+2.00`), whereas Base and **Direct Flow-DPO v2 (`col 5`, tie `0.00`)** both keep crisp `"We Can Code It"` lettering, the circuit-board tattoo, and bottom small print (which Off-Policy SFT `col 3` garbled into gibberish).

![Scene 030 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_030.jpg)

**Scene `#049` (`extract` — VLM Referee Visual-Fidelity Bias Nuance):**
On garment-extraction prompts, Base (`col 2`) washes out the model's face trying to fade the person, whereas post-trained checkpoints (`cols 3–5`, `+4.75`) keep crisp portrait and logo quality rather than cutting out a standalone T-shirt on white — illustrating why VLM referee `QA` prefers sharp subjects over partial fadeouts.

![Scene 049 5-Up Progression Strip](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_049.jpg)

**Scene `#037` (The Sole ID Loss Out of 40 Scenes — `9:16` Aspect-Ratio Request at Fixed `512×512`):**
Prompt asks to *"Convert this image into 9:16 aspect ratio for Instagram story."* Because training and benchmark inference run at square `512×512` (`resolution=512`), none of the square outputs can change canvas aspect ratio (`-3.50`).

![Scene 037 5-Up Honest Boundary Case](./qwen-image-direct-dpo/assets/direct_dpo_v2_strip_037.jpg)
