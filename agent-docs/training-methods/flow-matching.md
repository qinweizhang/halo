# Flow-Matching SFT and Flow-DPO

`FlowMatchingSFTTrainer` and `FlowDPOTrainer` (`halo/trainers/flow_matching.py`) train continuous-latent Diffusion Transformers (`Qwen/Qwen-Image-2.1`) on image generation and instruction-guided image editing datasets using `DistributedTrainerMixin` over `transformers.Trainer`.

## Objectives

- **Flow-Matching SFT (`scripts/training/flow_sft.py`, `halo launch flow-sft`).** Draws continuous noise levels `sigma` in `(0, 1)` from a logit-normal or uniform schedule shifted by latent sequence length (`sample_flow_sigmas` in `halo/models/qwen_image/scheduler_qwen_image.py`), forms interpolated target latents `z_t = (1 - sigma) * z_0 + sigma * eps`, prepends any packed condition-image latents, and minimizes velocity MSE `||v_theta(z_t, sigma, c) - (eps - z_0)||^2` over target latent tokens.
- **Flow-DPO (`scripts/training/preference/flow_dpo.py`, `halo launch preference/flow-dpo`).** Evaluates chosen (`z_0^w`) and rejected (`z_0^l`) edited latents at shared `(sigma, eps)` in one concatenated `[chosen; rejected]` policy pass and compares their velocity MSE against the frozen base policy (`-log sigmoid(-0.5 * beta * [(mse_policy_w - mse_ref_w) - (mse_policy_l - mse_ref_l)])`), plus an optional chosen-sample anchor weighted by `sft_loss_weight`. Under PEFT LoRA, the reference pass runs under `peft_model.disable_adapter()` with no second copy of the 7B DiT in GPU memory. Passing `init_adapter_path` merges a Stage-1 Flow-SFT LoRA into the DiT weights before wrapping the Stage-2 Flow-DPO adapter, setting the zero-VRAM reference policy to the SFT policy (`compose_peft_lora_adapters` in `halo/models/qwen_image/pipeline_qwen_image.py` folds both stages into one standalone PEFT checkpoint afterwards).

## Latent pre-encoding and dataset columns

With `cache_latents` enabled (the default in `FlowSFTScriptArguments` and `FlowDPOScriptArguments`; field defaults live in [Configuration Reference](../reference/configuration-reference.md#flow-matching-sft-and-flow-dpo)), `preencode_flow_splits` (`halo/data/flow_editing.py`) loads the frozen `Qwen3-VL` encoder and 64-channel RGBA VAE once before constructing the DiT, encodes every split row to CPU tensors, and releases both frozen towers before training starts. Datasets that already carry `target_latents`, `prompt_embeds`, `image_pad_mask`, and `target_shape` skip loading the frozen towers altogether.

- **Flow-SFT columns:** `prompt_field` (string or chat message list), optional `source_image_field` (PIL image, bytes, path, or list of reference images; set `null` for text-to-image), and `target_image_field`.
- **Flow-DPO columns:** `prompt_field`, optional `source_image_field`, `chosen_image_field`, and `rejected_image_field`.

All rows within a micro-batch must share the same spatial block layout (`img_shapes`) and condition-image slot positions. Fixed square resizing via `resolution` satisfies this for single-reference edits; mixed-reference-count datasets must use `per_device_train_batch_size: 1` with `gradient_accumulation_steps`.

## Launching

```bash
# Flow-Matching LoRA SFT
halo launch flow-sft examples/flow_sft/qwen_image/qwen-image-2.1-edit-lora.yaml -n 1 --report_to=none

# Flow-DPO LoRA preference optimization on referee-ranked edit pairs
halo launch preference/flow-dpo examples/preference/qwen_image/flow-dpo-qwen-image-2.1-edit-lora.yaml -n 1 --report_to=none
```
