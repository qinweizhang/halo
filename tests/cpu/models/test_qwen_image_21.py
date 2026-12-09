"""CPU tests for Qwen-Image-2.1 DiT, 64-channel RGBA VAE, scheduler, collators, and Flow-SFT / Flow-DPO trainers."""

from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModel

import halo.models.qwen_image.registration  # noqa: F401  triggers AutoConfig/AutoModel registration
from halo.configs.flow_matching import FlowDPOConfig, FlowMatchingSFTConfig
from halo.data.flow_editing import EncodedFlowRow, FlowEditingDataCollator, PreencodedFlowDataset
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.qwen_image.autoencoder_qwen_image import AutoencoderKLQwenImage21
from halo.models.qwen_image.configuration_qwen_image import (
    FlowMatchSchedulerConfig,
    QwenImage21Config,
    QwenImage21VAEConfig,
)
from halo.models.qwen_image.modeling_qwen_image import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
)
from halo.models.qwen_image.pipeline_qwen_image import (
    QwenImage21Pipeline,
    QwenImageConditioning,
    append_target_image_slots,
    compose_peft_lora_adapters,
    merge_lora_into_transformer,
)
from halo.models.qwen_image.scheduler_qwen_image import FlowMatchEulerDiscreteScheduler, sample_flow_sigmas
from halo.trainers.flow_matching import FlowDPOTrainer, FlowMatchingSFTTrainer


def _tiny_dit_config() -> QwenImage21Config:
    return QwenImage21Config(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        context_in_dim=32,
        mlp_ratio=2,
        axes_dims_rope=(4, 6, 6),
    )


def _tiny_encoded_row(*, seed: int, with_rejected: bool = False) -> EncodedFlowRow:
    gen = torch.Generator().manual_seed(seed)
    return EncodedFlowRow(
        prompt_embeds=torch.randn((8, 32), generator=gen, dtype=torch.float32),
        image_pad_mask=torch.tensor([False, False, False, False, True, True, True, True], dtype=torch.bool),
        condition_latents=torch.randn((16, 16), generator=gen, dtype=torch.float32),
        condition_shapes=[(1, 4, 4)],
        target_latents=torch.randn((16, 16), generator=gen, dtype=torch.float32),
        rejected_latents=torch.randn((16, 16), generator=gen, dtype=torch.float32) if with_rejected else None,
        target_shape=(1, 4, 4),
    )


def test_auto_registration_and_safetensors_roundtrip(tmp_path):
    prep_src = Path(halo.__file__).resolve().parent / "model_loading" / "model_preparation.py"
    assert "import halo.models.qwen_image.registration" in prep_src.read_text(encoding="utf-8")

    cfg = _tiny_dit_config()
    model = QwenImage21Transformer2DModel(cfg)
    model.save_pretrained(str(tmp_path))

    reloaded_cfg = AutoConfig.from_pretrained(str(tmp_path))
    assert isinstance(reloaded_cfg, QwenImage21Config)
    reloaded_model = AutoModel.from_pretrained(str(tmp_path))
    assert isinstance(reloaded_model, QwenImage21Transformer2DModel)

    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, reloaded_model.state_dict()[key]), key


def test_layers_property_exposes_blocks_to_fsdp_without_duplicate_parameters():
    model = QwenImage21Transformer2DModel(_tiny_dit_config())
    assert backbone_with_layers(model) is model
    assert decoder_layers(model) is model.transformer_blocks

    unique_params = list(model.named_parameters(remove_duplicate=True))
    all_params = list(model.named_parameters(remove_duplicate=False))
    assert len(unique_params) == len(all_params), "layers property must not register duplicate _modules entries"


def test_meta_device_construction_succeeds_for_disk_budget():
    cfg = _tiny_dit_config()
    with torch.device("meta"):
        shell = QwenImage21Transformer2DModel(cfg)
    assert sum(p.numel() for p in shell.parameters()) > 0


def test_block_causal_prefill_matches_prefix_kv_cache_decode():
    torch.manual_seed(0)
    model = QwenImage21Transformer2DModel(_tiny_dit_config()).eval()

    cond_latents = torch.randn(1, 16, 16)
    noisy_target = torch.randn(1, 16, 16)
    prompt_embeds = torch.randn(1, 8, 32)
    base_img_mask = torch.tensor([[False, False, False, False, True, True, True, True]])
    full_img_mask = append_target_image_slots(base_img_mask, 16)
    img_shapes = [[(1, 4, 4), (1, 4, 4)]]
    hidden = torch.cat([cond_latents, noisy_target], dim=1)

    cache = QwenImage21KVCache(num_layers=2)
    with torch.no_grad():
        _ = model(
            hidden_states=hidden,
            encoder_hidden_states=prompt_embeds,
            timestep=torch.tensor([0.75]),
            img_shapes=img_shapes,
            img_mask=full_img_mask,
            kv_cache=cache,
            kv_cache_mode="extract",
        )
        noisy_step2 = torch.randn(1, 16, 16)
        hidden_step2 = torch.cat([cond_latents, noisy_step2], dim=1)
        uncached = model(
            hidden_states=hidden_step2,
            encoder_hidden_states=prompt_embeds,
            timestep=torch.tensor([0.35]),
            img_shapes=img_shapes,
            img_mask=full_img_mask,
        ).sample[:, -16:]
        cached = model(
            hidden_states=hidden_step2,
            encoder_hidden_states=prompt_embeds,
            timestep=torch.tensor([0.35]),
            img_shapes=img_shapes,
            img_mask=full_img_mask,
            kv_cache=cache,
            kv_cache_mode="cached",
        ).sample[:, -16:]
    assert torch.allclose(uncached, cached, atol=1e-5, rtol=1e-5)


def test_tiny_vae_encode_decode_roundtrip_shapes():
    vae_cfg = QwenImage21VAEConfig(
        base_dim=16,
        decoder_base_dim=16,
        z_dim=8,
        dim_mult=(1, 2, 2),
        num_res_blocks=1,
        temperal_downsample=(False, False),
        latents_mean=[0.0] * 8,
        latents_std=[1.0] * 8,
        scale_factor_spatial=4,
    )
    vae = AutoencoderKLQwenImage21(vae_cfg).eval()
    rgba = torch.randn(1, 4, 1, 16, 16).clamp(-1.0, 1.0)
    with torch.no_grad():
        norm_latents = vae.encode_normalized(rgba)
        assert norm_latents.shape == (1, 8, 1, 4, 4)
        decoded = vae.decode_normalized(norm_latents)
        assert decoded.shape == (1, 4, 16, 16)


def test_flow_scheduler_and_collator_reject_mismatched_layouts():
    sched = FlowMatchEulerDiscreteScheduler(FlowMatchSchedulerConfig())
    sigmas = sample_flow_sigmas(4, image_seq_len=256, device=torch.device("cpu"))
    assert sigmas.shape == (4,) and bool(((sigmas > 0.0) & (sigmas < 1.0)).all())

    sched.set_timesteps(4, device="cpu", mu=0.5)
    sample = torch.randn(1, 16, 16)
    vel = torch.randn(1, 16, 16)
    next_sample = sched.step(vel, sched.timesteps[0], sample).prev_sample
    assert next_sample.shape == sample.shape

    collator = FlowEditingDataCollator(is_preference=False)
    row_a = _tiny_encoded_row(seed=1)
    row_b = _tiny_encoded_row(seed=2)
    row_b.target_shape = (1, 2, 8)
    with pytest.raises(ValueError, match="shared spatial layout"):
        collator([row_a, row_b])


def test_flow_sft_and_flow_dpo_lora_losses_backpropagate(tmp_path):
    torch.manual_seed(7)
    base_model = QwenImage21Transformer2DModel(_tiny_dit_config())
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["to_q", "to_v", "proj"],
        task_type=None,
    )

    # 1. Flow-Matching SFT loss + gradient checkpointing + eval + adapter save/reload forward
    sft_ds = PreencodedFlowDataset([_tiny_encoded_row(seed=i) for i in range(4)])
    sft_eval_ds = PreencodedFlowDataset([_tiny_encoded_row(seed=20 + i) for i in range(2)])
    sft_args = FlowMatchingSFTConfig(
        output_dir=str(tmp_path / "sft"),
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=True,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        report_to="none",
    )
    sft_trainer = FlowMatchingSFTTrainer(
        model=base_model,
        args=sft_args,
        train_dataset=sft_ds,
        eval_dataset=sft_eval_ds,
        peft_config=lora_cfg,
        parallelism_config=ParallelismConfig(),
    )
    assert type(sft_trainer.model) is PeftModel
    sft_trainer.model.gradient_checkpointing_enable()
    sft_batch = FlowEditingDataCollator(is_preference=False)([sft_ds[0], sft_ds[1]])
    sft_loss = sft_trainer.compute_loss(sft_trainer.model, sft_batch)
    sft_loss.backward()
    lora_grads = [p.grad for n, p in sft_trainer.model.named_parameters() if "lora_" in n and p.requires_grad]
    assert lora_grads and any(g is not None and g.abs().sum() > 0 for g in lora_grads)
    sft_eval_metrics = sft_trainer.evaluate()
    assert "eval_flow/mse" in sft_eval_metrics

    adapter_dir = tmp_path / "saved_adapter"
    sft_trainer.save_model(str(adapter_dir))
    reloaded_peft = PeftModel.from_pretrained(QwenImage21Transformer2DModel(_tiny_dit_config()), str(adapter_dir))
    assert type(reloaded_peft) is PeftModel
    with torch.no_grad():
        reloaded_loss = sft_trainer.compute_loss(reloaded_peft, sft_batch)
    assert torch.isfinite(reloaded_loss)

    # 2. Flow-DPO loss with zero-VRAM disable_adapter() reference pass
    dpo_base = get_peft_model(QwenImage21Transformer2DModel(_tiny_dit_config()), lora_cfg)
    for name, param in dpo_base.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.05)
    dpo_ds = PreencodedFlowDataset([_tiny_encoded_row(seed=10 + i, with_rejected=True) for i in range(4)])
    dpo_args = FlowDPOConfig(
        output_dir=str(tmp_path / "dpo"),
        use_cpu=True,
        bf16=False,
        fp16=False,
        beta=50.0,
        sft_loss_weight=0.1,
        gradient_checkpointing=False,
        per_device_train_batch_size=2,
        report_to="none",
    )
    dpo_trainer = FlowDPOTrainer(
        model=dpo_base,
        args=dpo_args,
        train_dataset=dpo_ds,
        parallelism_config=ParallelismConfig(),
    )
    dpo_batch = FlowEditingDataCollator(is_preference=True)([dpo_ds[0], dpo_ds[1]])
    dpo_loss = dpo_trainer.compute_loss(dpo_trainer.model, dpo_batch)
    dpo_loss.backward()
    dpo_grads = [p.grad for n, p in dpo_trainer.model.named_parameters() if "lora_" in n and p.requires_grad]
    assert dpo_grads and any(g is not None and g.abs().sum() > 0 for g in dpo_grads)


def test_two_stage_sft_to_dpo_lora_composition_is_exact(tmp_path):
    torch.manual_seed(11)
    cfg = _tiny_dit_config()
    raw_base = QwenImage21Transformer2DModel(cfg)
    base_state = {k: v.clone() for k, v in raw_base.state_dict().items()}

    lora_1 = LoraConfig(r=4, lora_alpha=8, target_modules=["to_q", "to_v", "proj"], task_type=None)
    sft_peft = get_peft_model(raw_base, lora_1)
    for name, param in sft_peft.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.08)
    sft_dir = tmp_path / "stage1_sft"
    sft_peft.save_pretrained(str(sft_dir))

    # Stage 2: merge Stage-1 SFT into fresh base DiT, wrap Stage-2 DPO LoRA, verify step-0 reference margin is 0
    stage2_dit = QwenImage21Transformer2DModel(cfg)
    stage2_dit.load_state_dict(base_state)
    stage2_dit = merge_lora_into_transformer(stage2_dit, sft_dir)

    lora_2 = LoraConfig(r=4, lora_alpha=8, target_modules=["to_q", "to_v", "proj"], task_type=None)
    dpo_ds = PreencodedFlowDataset([_tiny_encoded_row(seed=30 + i, with_rejected=True) for i in range(2)])
    dpo_args = FlowDPOConfig(
        output_dir=str(tmp_path / "stage2_dpo_out"),
        use_cpu=True,
        bf16=False,
        fp16=False,
        beta=100.0,
        sft_loss_weight=0.0,
        gradient_checkpointing=False,
        per_device_train_batch_size=2,
        report_to="none",
    )
    dpo_trainer = FlowDPOTrainer(
        model=stage2_dit,
        args=dpo_args,
        train_dataset=dpo_ds,
        peft_config=lora_2,
        parallelism_config=ParallelismConfig(),
    )
    dpo_batch = FlowEditingDataCollator(is_preference=True)([dpo_ds[0], dpo_ds[1]])
    with torch.no_grad():
        _, init_metrics = dpo_trainer.get_batch_loss_metrics(dpo_trainer.model, dpo_batch, train_eval="eval")
    assert abs(float(init_metrics["rewards/margins"])) < 1e-5

    # Perturb Stage-2 lora_B to simulate trained DPO weights, save Stage-2 adapter, and compose into one standalone LoRA
    for name, param in dpo_trainer.model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.06)
    dpo_dir = tmp_path / "stage2_dpo"
    dpo_trainer.save_model(str(dpo_dir))

    composed_dir = compose_peft_lora_adapters(sft_dir, dpo_dir, tmp_path / "composed_lora")
    fresh_dit = QwenImage21Transformer2DModel(cfg)
    fresh_dit.load_state_dict(base_state)
    composed_peft = PeftModel.from_pretrained(fresh_dit, str(composed_dir), is_trainable=False).eval()
    dpo_trainer.model.eval()

    with torch.no_grad():
        ref_out = dpo_trainer.model(
            hidden_states=torch.cat([dpo_batch["condition_latents"], dpo_batch["target_latents"]], dim=1),
            encoder_hidden_states=dpo_batch["prompt_embeds"],
            timestep=torch.tensor([0.5, 0.5]),
            img_shapes=dpo_batch["img_shapes"],
            img_mask=dpo_batch["img_mask"],
        ).sample
        comp_out = composed_peft(
            hidden_states=torch.cat([dpo_batch["condition_latents"], dpo_batch["target_latents"]], dim=1),
            encoder_hidden_states=dpo_batch["prompt_embeds"],
            timestep=torch.tensor([0.5, 0.5]),
            img_shapes=dpo_batch["img_shapes"],
            img_mask=dpo_batch["img_mask"],
        ).sample
    assert torch.allclose(ref_out, comp_out, atol=1e-5, rtol=1e-5)

    # Also verify single-DiT multi-adapter switching (Base / SFT / SFT+DPO) used by eval_qwen_image_editing.py
    eval_dit = QwenImage21Transformer2DModel(cfg)
    eval_dit.load_state_dict(base_state)
    eval_base_ref = QwenImage21Transformer2DModel(cfg)
    eval_base_ref.load_state_dict(base_state)
    eval_base_ref.eval()

    multi_peft = PeftModel.from_pretrained(eval_dit, str(sft_dir), is_trainable=False)
    multi_peft.load_adapter(str(composed_dir), adapter_name="dpo", is_trainable=False)
    multi_peft.eval()

    hidden_in = torch.cat([dpo_batch["condition_latents"], dpo_batch["target_latents"]], dim=1)
    t_in = torch.tensor([0.5, 0.5])
    with torch.no_grad():
        expected_base = eval_base_ref(
            hidden_states=hidden_in,
            encoder_hidden_states=dpo_batch["prompt_embeds"],
            timestep=t_in,
            img_shapes=dpo_batch["img_shapes"],
            img_mask=dpo_batch["img_mask"],
        ).sample
        with multi_peft.disable_adapter():
            got_base = multi_peft(
                hidden_states=hidden_in,
                encoder_hidden_states=dpo_batch["prompt_embeds"],
                timestep=t_in,
                img_shapes=dpo_batch["img_shapes"],
                img_mask=dpo_batch["img_mask"],
            ).sample
        multi_peft.set_adapter("dpo")
        got_dpo = multi_peft(
            hidden_states=hidden_in,
            encoder_hidden_states=dpo_batch["prompt_embeds"],
            timestep=t_in,
            img_shapes=dpo_batch["img_shapes"],
            img_mask=dpo_batch["img_mask"],
        ).sample
    assert torch.allclose(expected_base, got_base, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_out, got_dpo, atol=1e-5, rtol=1e-5)


def test_batched_multi_seed_pipeline_matches_single_seed_runs():
    import numpy as np

    torch.manual_seed(0)
    dit = QwenImage21Transformer2DModel(_tiny_dit_config()).eval()
    vae_cfg = QwenImage21VAEConfig(
        base_dim=16,
        decoder_base_dim=16,
        z_dim=16,
        dim_mult=(1, 1, 1),
        num_res_blocks=1,
        temperal_downsample=(False, False),
        latents_mean=[0.0] * 16,
        latents_std=[1.0] * 16,
        scale_factor_spatial=4,
    )
    vae = AutoencoderKLQwenImage21(vae_cfg).eval()
    sched = FlowMatchEulerDiscreteScheduler(FlowMatchSchedulerConfig())
    pipe = QwenImage21Pipeline(
        transformer=dit,
        vae=vae,
        text_encoder=dit,  # unused when precomputed conditioning is passed
        processor=None,
        scheduler=sched,
        sample_sigmas=[1.0, 0.5],
    )
    cond = QwenImageConditioning(
        prompt_embeds=torch.randn(1, 8, 32),
        prompt_embeds_mask=None,
        image_pad_mask=torch.tensor([[False, False, False, False, True, True, True, True]]),
        condition_latents=torch.randn(1, 16, 16),
        condition_shapes=[(1, 4, 4)],
    )

    single_a = pipe("edit", width=64, height=64, seed=11, conditioning=cond)[0]
    single_b = pipe("edit", width=64, height=64, seed=29, conditioning=cond)[0]
    batched = pipe("edit", width=64, height=64, seeds=[11, 29], conditioning=cond)

    assert len(batched) == 2
    assert np.allclose(np.asarray(single_a), np.asarray(batched[0]), atol=1)
    assert np.allclose(np.asarray(single_b), np.asarray(batched[1]), atol=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
