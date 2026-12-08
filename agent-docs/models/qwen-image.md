# Qwen-Image-2.1

`Qwen/Qwen-Image-2.1` (and `Qwen/Qwen-Image-2.1-Turbo`) is a 7B single-stream block-causal Diffusion Transformer paired with a frozen 8B `Qwen3VLForConditionalGeneration` text-and-vision encoder and a frozen 64-channel RGBA spatial VAE (`AutoencoderKLQwenImage21`). Because the Halo container image ships without `diffusers`, the DiT, VAE, Euler flow-matching scheduler, and conditioning pipeline live as pure-PyTorch `transformers.PreTrainedModel` modules under `halo/models/qwen_image/`.

## Architecture and conditioning

- `QwenImage21Transformer2DModel` (`model_type: qwen_image_21`) runs 32 single-stream blocks (`attention_head_dim: 128`, `num_attention_heads: 32`, `mlp_ratio: 3`, `in_channels: 64`, `patch_size: 1`) sharing one top-level adaptive modulation projection (`modulation`). Under `causal_condition: true`, prompt and condition-image tokens take `t = 0` modulation while target-image tokens take the sampled timestep `sigma`, so prefix keys and values stay step-independent across inference steps (`QwenImage21KVCache`).
- The DiT was trained on `Qwen3-VL`'s final decoder layer hidden state before `text_model.norm`. On `transformers >= 5.0` `outputs.hidden_states[-1]` is post-norm by default, so `encode_qwen_vl_prompts` (`halo/models/qwen_image/pipeline_qwen_image.py`) installs a scoped forward hook on `text_model.norm` that returns its unnormalized input.
- Condition images are alpha-composited onto white RGB for `Qwen3VLProcessor` while `AutoencoderKLQwenImage21` encodes and decodes all four RGBA channels normalized by its 64-channel `latents_mean` and `latents_std`.

## Parallelism and LoRA

- `QwenImage21Transformer2DModel` exposes `layers` as a property over `transformer_blocks` (each a `GradientCheckpointingLayer`), so `apply_fsdp2_per_layer` shards consecutive 2-block units under FSDP2 without registering duplicate parameters.
- Context Parallelism (`CP`), Pipeline Parallelism (`PP`), Expert Parallelism (`EP`), Expert Tensor Parallelism (`ETP`), and Tensor Parallelism (`TP`) are refused at startup in `scripts/training/flow_sft.py` and `scripts/training/preference/flow_dpo.py`.
- Both Flow-SFT and Flow-DPO set `lora_task_type` to `None` so PEFT wraps the DiT in base `PeftModel` rather than `PeftModelForCausalLM` or `PeftModelForFeatureExtraction`. Standard linear targets (`to_q`, `to_k`, `to_v`, `to_out.0`, `proj`, `gate_layer`, `out`) save and exact-resume through Halo's DTensor adapter saver (`save_peft_adapters`) and keep checkpoint key compatibility with upstream `QwenImage21Pipeline`.

## Recipes and tools

- Flow-Matching LoRA SFT: `examples/flow_sft/qwen_image/qwen-image-2.1-edit-lora.yaml` (`halo launch flow-sft`).
- Flow-DPO LoRA preference optimization: `examples/preference/qwen_image/flow-dpo-qwen-image-2.1-edit-lora.yaml` (`halo launch preference/flow-dpo`).
- Standalone generation and Best-of-N candidate dump: `scripts/inference/generate_qwen_image.py`.
