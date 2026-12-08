"""Distributed Flow-Matching SFT and Flow-DPO trainers for continuous-latent DiT image generation and editing."""

import copy
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedModel, Trainer
from transformers.trainer_callback import TrainerCallback

from halo.configs.flow_matching import FlowDPOConfig, FlowMatchingSFTConfig
from halo.data.flow_editing import FlowEditingDataCollator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.models.introspection.unwrapping import find_peft_model
from halo.models.qwen_image.configuration_qwen_image import FlowMatchSchedulerConfig
from halo.models.qwen_image.scheduler_qwen_image import sample_flow_sigmas
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin


def _build_noisy_model_input(
    target_latents: torch.Tensor,
    condition_latents: torch.Tensor | None,
    sigmas: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ``(model_input, target_velocity)`` where ``z_t = (1 - sigma) * z_0 + sigma * noise``."""
    sigma_view = sigmas.to(dtype=target_latents.dtype).view(-1, 1, 1)
    noisy_target = (1.0 - sigma_view) * target_latents + sigma_view * noise
    target_velocity = noise - target_latents
    if condition_latents is not None:
        model_input = torch.cat([condition_latents, noisy_target], dim=1)
    else:
        model_input = noisy_target
    return model_input, target_velocity


def _predict_target_velocity(
    model: nn.Module,
    *,
    model_input: torch.Tensor,
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: torch.Tensor | None,
    sigmas: torch.Tensor,
    img_shapes: list[list[tuple[int, int, int]]],
    img_mask: torch.Tensor,
    target_tokens: int,
) -> torch.Tensor:
    """Run ``model`` and slice the trailing ``target_tokens`` velocity predictions."""
    outputs = model(
        hidden_states=model_input,
        encoder_hidden_states=prompt_embeds,
        timestep=sigmas.to(dtype=model_input.dtype),
        img_shapes=img_shapes,
        img_mask=img_mask,
        encoder_hidden_states_mask=prompt_embeds_mask,
        return_dict=True,
    )
    sample = outputs.sample
    assert sample is not None
    return sample[:, -target_tokens:]


class FlowMatchingSFTTrainer(StoredMetricsMixin, DistributedTrainerMixin, Trainer):
    """Distributed flow-matching velocity-MSE SFT trainer for ``QwenImage21Transformer2DModel``."""

    _tag_names = ["halo", "flow-matching", "qwen-image-2.1"]

    SUPPORTS_CP = False
    PP_REFUSAL = "flow-matching denoising forwards conditioning and image latents jointly with no stage split"
    LOSS_IS_OWN_MEAN = True

    def __init__(
        self,
        model: PreTrainedModel | nn.Module,
        args: FlowMatchingSFTConfig | None = None,
        data_collator: Callable[[list[Any]], dict[str, Any]] | None = None,
        train_dataset: TorchDataset | None = None,
        eval_dataset: TorchDataset | dict[str, TorchDataset] | None = None,
        processing_class: Any | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        peft_config: Any | None = None,
        scheduler_config: FlowMatchSchedulerConfig | None = None,
        parallelism_config: ParallelismConfig | None = None,
        save_sharded_ep: bool = False,
        dataset_presharded: bool = False,
        **kwargs,
    ) -> None:
        if args is None:
            args = FlowMatchingSFTConfig("flow-sft-output")
        args.use_liger_kernel = False
        self._scheduler_config = scheduler_config or FlowMatchSchedulerConfig()

        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            dataset_presharded=dataset_presharded,
            model=model,
            peft_config=peft_config,
        )
        model = dist_kwargs.pop("model")
        peft_config = dist_kwargs.pop("peft_config")
        model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            model, peft_config, args, disable_dropout=True, merge_existing=False
        )

        if data_collator is None:
            data_collator = FlowEditingDataCollator(is_preference=False)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            **dist_kwargs,
        )
        if hasattr(self.model, "add_model_tags"):
            self.model.add_model_tags(self._tag_names)
        self._configure_distributed_modes()

    def _sample_noise_and_sigmas(
        self,
        target_latents: torch.Tensor,
        *,
        train_eval: Literal["train", "eval"],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = target_latents.shape
        device = target_latents.device
        eval_gen: torch.Generator | None = None
        if train_eval == "eval":
            eval_gen = torch.Generator(device=device).manual_seed(int(self.args.seed))
        sigmas = sample_flow_sigmas(
            batch_size,
            image_seq_len=seq_len,
            device=device,
            weighting_scheme=self.args.weighting_scheme,
            logit_mean=self.args.logit_mean,
            logit_std=self.args.logit_std,
            scheduler_config=self._scheduler_config,
            generator=eval_gen,
        )
        noise = torch.randn(
            target_latents.shape,
            generator=eval_gen,
            device=device,
            dtype=target_latents.dtype,
        )
        return sigmas, noise

    def get_batch_loss_metrics(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        *,
        train_eval: Literal["train", "eval"],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute per-sample flow-matching velocity MSE and detached scalar metrics."""
        target_latents: torch.Tensor = inputs["target_latents"]
        condition_latents: torch.Tensor | None = inputs.get("condition_latents")
        prompt_embeds: torch.Tensor = inputs["prompt_embeds"]
        prompt_embeds_mask: torch.Tensor | None = inputs.get("prompt_embeds_mask")
        img_mask: torch.Tensor = inputs["img_mask"]
        img_shapes: list[list[tuple[int, int, int]]] = inputs["img_shapes"]

        sigmas, noise = self._sample_noise_and_sigmas(target_latents, train_eval=train_eval)
        model_input, target_velocity = _build_noisy_model_input(target_latents, condition_latents, sigmas, noise)
        pred_velocity = _predict_target_velocity(
            model,
            model_input=model_input,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            sigmas=sigmas,
            img_shapes=img_shapes,
            img_mask=img_mask,
            target_tokens=int(target_latents.shape[1]),
        )

        per_row_mse = (pred_velocity.float() - target_velocity.float()).pow(2).mean(dim=(1, 2))
        kept = self.eval_split_rows(per_row_mse.size(0)) if train_eval == "eval" else per_row_mse.size(0)
        if kept <= 0:
            zero = per_row_mse.sum() * 0.0
            return zero, {"flow/mse": zero.detach(), "flow/mean_sigma": sigmas.mean().detach()}
        loss = per_row_mse[:kept].mean()
        metrics = {
            "flow/mse": loss.detach(),
            "flow/mean_sigma": sigmas[:kept].mean().detach(),
        }
        return loss, metrics

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del num_items_in_batch
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            loss, metrics = self.get_batch_loss_metrics(model, inputs, train_eval="train")
        self.store_metrics(metrics, train_eval="train")
        return (loss, metrics) if return_outputs else loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del prediction_loss_only, ignore_keys
        prepared = self._prepare_inputs(inputs)
        batch_rows = int(prepared["target_latents"].size(0))
        with torch.no_grad(), peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            loss, metrics = self.get_batch_loss_metrics(model, prepared, train_eval="eval")
        self.store_metrics(metrics, train_eval="eval", rows=self.eval_split_rows(batch_rows))
        return loss.detach(), None, None


class FlowDPOTrainer(FlowMatchingSFTTrainer):
    """Distributed Flow-DPO preference trainer comparing chosen vs rejected velocity MSE against frozen reference."""

    _tag_names = ["halo", "flow-dpo", "qwen-image-2.1"]
    FORWARD_ROWS_PER_EXAMPLE = 2

    def __init__(
        self,
        model: PreTrainedModel | nn.Module,
        args: FlowDPOConfig | None = None,
        data_collator: Callable[[list[Any]], dict[str, Any]] | None = None,
        ref_model: PreTrainedModel | nn.Module | None = None,
        **kwargs,
    ) -> None:
        if args is None:
            args = FlowDPOConfig("flow-dpo-output")
        if data_collator is None:
            data_collator = FlowEditingDataCollator(is_preference=True)

        self._frozen_ref_model: nn.Module | None = None
        peft_cfg = kwargs.get("peft_config")
        if peft_cfg is None and find_peft_model(model) is None:
            frozen_ref = copy.deepcopy(model) if ref_model is None else ref_model
            frozen_ref.eval()
            frozen_ref.requires_grad_(False)
            self._frozen_ref_model = frozen_ref
        elif ref_model is not None:
            ref_model.eval()
            ref_model.requires_grad_(False)
            self._frozen_ref_model = ref_model

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            **kwargs,
        )

    def _concatenated_velocity_mse(
        self,
        active_model: nn.Module,
        *,
        chosen_input: torch.Tensor,
        rejected_input: torch.Tensor,
        chosen_velocity: torch.Tensor,
        rejected_velocity: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        sigmas: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        target_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair_input = torch.cat([chosen_input, rejected_input], dim=0)
        pair_prompts = torch.cat([prompt_embeds, prompt_embeds], dim=0)
        pair_prompt_mask = (
            torch.cat([prompt_embeds_mask, prompt_embeds_mask], dim=0) if prompt_embeds_mask is not None else None
        )
        pair_sigmas = torch.cat([sigmas, sigmas], dim=0)
        pair_img_mask = torch.cat([img_mask, img_mask], dim=0)
        pair_shapes = [*img_shapes, *img_shapes]

        pred = _predict_target_velocity(
            active_model,
            model_input=pair_input,
            prompt_embeds=pair_prompts,
            prompt_embeds_mask=pair_prompt_mask,
            sigmas=pair_sigmas,
            img_shapes=pair_shapes,
            img_mask=pair_img_mask,
            target_tokens=target_tokens,
        )
        pred_chosen, pred_rejected = pred.chunk(2, dim=0)
        mse_chosen = (pred_chosen.float() - chosen_velocity.float()).pow(2).mean(dim=(1, 2))
        mse_rejected = (pred_rejected.float() - rejected_velocity.float()).pow(2).mean(dim=(1, 2))
        return mse_chosen, mse_rejected

    def _reference_velocity_mse(
        self,
        model: nn.Module,
        *,
        chosen_input: torch.Tensor,
        rejected_input: torch.Tensor,
        chosen_velocity: torch.Tensor,
        rejected_velocity: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        sigmas: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        target_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        peft_model = find_peft_model(model)
        if peft_model is not None and self._frozen_ref_model is None:
            with torch.no_grad(), peft_model.disable_adapter():
                return self._concatenated_velocity_mse(
                    model,
                    chosen_input=chosen_input,
                    rejected_input=rejected_input,
                    chosen_velocity=chosen_velocity,
                    rejected_velocity=rejected_velocity,
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask,
                    sigmas=sigmas,
                    img_shapes=img_shapes,
                    img_mask=img_mask,
                    target_tokens=target_tokens,
                )
        if self._frozen_ref_model is None:
            raise RuntimeError("FlowDPOTrainer has neither a PeftModel adapter nor a frozen reference model.")
        if next(self._frozen_ref_model.parameters()).device != chosen_input.device:
            self._frozen_ref_model = self._frozen_ref_model.to(chosen_input.device)
        with torch.no_grad():
            return self._concatenated_velocity_mse(
                self._frozen_ref_model,
                chosen_input=chosen_input,
                rejected_input=rejected_input,
                chosen_velocity=chosen_velocity,
                rejected_velocity=rejected_velocity,
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_embeds_mask,
                sigmas=sigmas,
                img_shapes=img_shapes,
                img_mask=img_mask,
                target_tokens=target_tokens,
            )

    def get_batch_loss_metrics(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        *,
        train_eval: Literal["train", "eval"],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute Flow-DPO log-sigmoid preference loss and reward margin metrics at shared ``(sigma, noise)``."""
        assert isinstance(self.args, FlowDPOConfig)
        chosen_latents: torch.Tensor = inputs["target_latents"]
        rejected_latents: torch.Tensor = inputs["rejected_latents"]
        condition_latents: torch.Tensor | None = inputs.get("condition_latents")
        prompt_embeds: torch.Tensor = inputs["prompt_embeds"]
        prompt_embeds_mask: torch.Tensor | None = inputs.get("prompt_embeds_mask")
        img_mask: torch.Tensor = inputs["img_mask"]
        img_shapes: list[list[tuple[int, int, int]]] = inputs["img_shapes"]
        target_tokens = int(chosen_latents.shape[1])

        sigmas, noise = self._sample_noise_and_sigmas(chosen_latents, train_eval=train_eval)
        chosen_input, chosen_velocity = _build_noisy_model_input(chosen_latents, condition_latents, sigmas, noise)
        rejected_input, rejected_velocity = _build_noisy_model_input(
            rejected_latents, condition_latents, sigmas, noise
        )

        policy_mse_w, policy_mse_l = self._concatenated_velocity_mse(
            model,
            chosen_input=chosen_input,
            rejected_input=rejected_input,
            chosen_velocity=chosen_velocity,
            rejected_velocity=rejected_velocity,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            sigmas=sigmas,
            img_shapes=img_shapes,
            img_mask=img_mask,
            target_tokens=target_tokens,
        )
        ref_mse_w, ref_mse_l = self._reference_velocity_mse(
            model,
            chosen_input=chosen_input,
            rejected_input=rejected_input,
            chosen_velocity=chosen_velocity,
            rejected_velocity=rejected_velocity,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            sigmas=sigmas,
            img_shapes=img_shapes,
            img_mask=img_mask,
            target_tokens=target_tokens,
        )

        beta = float(self.args.beta)
        chosen_rewards = -0.5 * beta * (policy_mse_w - ref_mse_w)
        rejected_rewards = -0.5 * beta * (policy_mse_l - ref_mse_l)
        logits = chosen_rewards - rejected_rewards
        dpo_losses = -F.logsigmoid(logits)

        kept = self.eval_split_rows(dpo_losses.size(0)) if train_eval == "eval" else dpo_losses.size(0)
        if kept <= 0:
            zero = dpo_losses.sum() * 0.0
            empty_metrics = {
                "rewards/chosen": zero.detach(),
                "rewards/rejected": zero.detach(),
                "rewards/margins": zero.detach(),
                "rewards/accuracies": zero.detach(),
                "flow/chosen_mse": zero.detach(),
                "flow/rejected_mse": zero.detach(),
            }
            return zero, empty_metrics

        dpo_loss = dpo_losses[:kept].mean()
        chosen_sft_mse = policy_mse_w[:kept].mean()
        total_loss = dpo_loss + float(self.args.sft_loss_weight) * chosen_sft_mse
        margins = (chosen_rewards[:kept] - rejected_rewards[:kept]).mean()
        accuracies = (chosen_rewards[:kept] > rejected_rewards[:kept]).float().mean()
        metrics = {
            "rewards/chosen": chosen_rewards[:kept].mean().detach(),
            "rewards/rejected": rejected_rewards[:kept].mean().detach(),
            "rewards/margins": margins.detach(),
            "rewards/accuracies": accuracies.detach(),
            "flow/chosen_mse": chosen_sft_mse.detach(),
            "flow/rejected_mse": policy_mse_l[:kept].mean().detach(),
        }
        return total_loss, metrics
