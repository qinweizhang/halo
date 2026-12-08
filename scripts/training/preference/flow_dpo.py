#!/usr/bin/env python3
"""Distributed Flow-DPO preference optimization entry script for Qwen-Image-2.1."""

import logging

import torch

from halo.config_validation import reject_unsupported_args
from halo.configs.flow_matching import FlowDPOConfig, FlowDPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.flow_editing import (
    FlowConditionEncoder,
    FlowEditingDataCollator,
    preencode_flow_splits,
)
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.qwen_image.configuration_qwen_image import FlowMatchSchedulerConfig
from halo.models.qwen_image.modeling_qwen_image import load_qwen_image_transformer
from halo.models.qwen_image.pipeline_qwen_image import merge_lora_into_transformer, resolve_qwen_image_repo
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.flow_matching import FlowDPOTrainer

logger = logging.getLogger(__name__)


def _reject_unsupported_flow_parallelism(parallelism_config) -> None:
    if parallelism_config.has_ep_group or parallelism_config.is_expert_tp_mode or parallelism_config.is_tp_mode:
        raise ValueError(
            "Flow-DPO on Qwen-Image-2.1 supports single-GPU and FSDP2 data parallelism only; "
            "expert_parallel_size, expert_tensor_parallel_size, and tensor_parallel_size must remain 1."
        )


def _resolve_run_dtype(training_config: FlowDPOConfig) -> torch.dtype:
    if training_config.bf16:
        return torch.bfloat16
    if training_config.fp16:
        return torch.float16
    return torch.float32


def _resolve_repo_across_ranks(model_name_or_path: str, revision: str | None):
    if is_global_main_process():
        resolve_qwen_image_repo(model_name_or_path, revision=revision)
    barrier()
    return resolve_qwen_image_repo(model_name_or_path, revision=revision)


def main() -> None:
    args, flow_config, model_config, dist_args = parse_script_args(
        FlowDPOScriptArguments, FlowDPOConfig, ModelArguments, ParallelismArguments
    )
    reject_unsupported_args("Flow-DPO", text_only_model=args.text_only_model)

    context = init_training_script(
        args,
        flow_config,
        model_config,
        dist_args,
        script_prefix="flow-dpo",
        trainer_cls=FlowDPOTrainer,
        split_expert_lora=False,
    )
    parallelism_config = context.parallelism_config
    _reject_unsupported_flow_parallelism(parallelism_config)

    ds, dataset_presharded = load_script_datasets(args, parallelism_config)
    raw_train = ds["train"]
    raw_eval = ds.get("test") if flow_config.eval_strategy != "no" else None

    base_repo_dir = _resolve_repo_across_ranks(model_config.model_name_or_path, model_config.model_revision)
    transformer_source = (
        base_repo_dir
        if context.model_source == model_config.model_name_or_path
        else _resolve_repo_across_ranks(context.model_source, None)
    )

    run_dtype = _resolve_run_dtype(flow_config)
    encode_device = (
        torch.device("cuda", context.local_rank)
        if torch.cuda.is_available() and not flow_config.use_cpu
        else torch.device("cpu")
    )

    live_encoder: FlowConditionEncoder | None = None
    if args.cache_latents:
        train_dataset, eval_dataset = preencode_flow_splits(
            base_repo_dir,
            train_dataset=raw_train,
            eval_dataset=raw_eval,
            prompt_field=args.prompt_field,
            source_image_field=args.source_image_field,
            target_image_field=args.chosen_image_field,
            rejected_image_field=args.rejected_image_field,
            resolution=args.resolution,
            device=encode_device,
            dtype=run_dtype,
        )
    else:
        train_dataset = raw_train
        eval_dataset = raw_eval
        live_encoder = FlowConditionEncoder.from_repo(
            base_repo_dir,
            resolution=args.resolution,
            device=encode_device,
            dtype=run_dtype,
        )

    model = load_qwen_image_transformer(transformer_source, dtype=run_dtype)
    if args.init_adapter_path:
        model = merge_lora_into_transformer(model, args.init_adapter_path)
    if model_config.use_peft:
        model_config.lora_task_type = None
    peft_config = configure_adapter_training(args, model, model_config, expected_task_type=None)

    sched_cfg_path = base_repo_dir / "scheduler" / "scheduler_config.json"
    scheduler_config = (
        FlowMatchSchedulerConfig.from_json_path(sched_cfg_path)
        if sched_cfg_path.is_file()
        else FlowMatchSchedulerConfig()
    )
    collator = FlowEditingDataCollator(
        is_preference=True,
        live_encoder=live_encoder,
        prompt_field=args.prompt_field,
        source_image_field=args.source_image_field,
        target_image_field=args.chosen_image_field,
        rejected_image_field=args.rejected_image_field,
    )

    barrier()
    callbacks = configure_balancing_and_build_callbacks(args, flow_config, model, context)

    trainer = FlowDPOTrainer(
        model=model,
        args=flow_config,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=callbacks,
        peft_config=peft_config,
        scheduler_config=scheduler_config,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )

    run_trainer(
        trainer,
        context,
        method_name="Flow-DPO",
        extra_start_log=(
            f"Resolution: {args.resolution}x{args.resolution}",
            f"Flow-DPO beta: {flow_config.beta} (sft_loss_weight={flow_config.sft_loss_weight})",
            f"Latent cache: {'pre-encoded' if args.cache_latents else 'live'}",
            *((f"Reference / warm-start SFT LoRA: {args.init_adapter_path}",) if args.init_adapter_path else ()),
        ),
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
