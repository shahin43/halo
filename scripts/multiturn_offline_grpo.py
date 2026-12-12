#!/usr/bin/env python3
"""Assistant-masked Multi-Turn Offline GRPO built on Halo 1.3.1's OfflineGRPOTrainer.

Why this exists:
  Halo 1.3.1's stock OfflineGRPOTrainer supervises every token in `completion_input_ids`,
  which works for single-turn completions (GSM8K/MATH) but would backpropagate policy
  gradients into environment tool-output tokens on multi-turn agent trajectories.

  This lightweight wrapper reuses Halo 1.3.1's own `resolve_span_bounds` and
  `resolve_completion_spans` (which automatically detect Gemma 4's injected
  `<|tool_response>...<tool_response|>` blocks and `<|turn>user` turns) to build a
  per-token `loss_mask` that is 1 strictly on assistant-generated tokens and 0 on all
  tool observations / user retry turns, while keeping `completion_attention_mask = 1`
  across every real token so full causal self-attention conditions on all tool outputs.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase
from trl.trainer.utils import pad

from halo.config_validation import reject_unsupported_args
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template, warn_if_reply_misses_generation_prompt
from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPODataCollatorWithPadding,
)
from halo.data.completion_spans import (
    PADDED_SPAN_POLICY,
    SpanBounds,
    resolve_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.render_columns import alias_images_column, render_column_checks_across_ranks
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

logger = logging.getLogger(__name__)


def _build_assistant_mask(
    completion_ids: list[int],
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds,
) -> list[int]:
    """Return a 0/1 mask of len(completion_ids) with 1 strictly on assistant-generated tokens."""
    if not completion_ids:
        return []
    starts, ends = resolve_completion_spans(
        completion_ids,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        span_bounds=span_bounds,
        include_marker=False,
        bound_by_next_start=True,
        eos_fallback_to_end=False,
    )
    mask = [0] * len(completion_ids)
    for start, end in zip(starts, ends, strict=True):
        if end == -1 or start > end:
            continue
        hi = min(end + 1, len(completion_ids))
        for pos in range(start, hi):
            mask[pos] = 1
    return mask


@dataclass
class MultiTurnOfflineGRPODataCollator(OfflineGRPODataCollatorWithPadding):
    """Collator that keeps full `completion_attention_mask` for causal attention, plus
    an assistant-only `loss_mask` that zeros out tool observations and user retries."""

    response_token_ids: list[int] = field(default_factory=list)
    eos_token_ids: frozenset[int] = field(default_factory=frozenset)
    span_bounds: SpanBounds = field(default_factory=SpanBounds)
    _logged_mask_stats: bool = field(default=False, init=False, repr=False)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        output = super().__call__(features)
        loss_masks: list[torch.Tensor] = []
        total_real = 0
        total_asst = 0
        for example in features:
            comp_ids = example["completion_input_ids"]
            if not comp_ids:
                loss_masks.append(torch.zeros(1, dtype=torch.long))
                continue
            m = _build_assistant_mask(comp_ids, self.response_token_ids, self.eos_token_ids, self.span_bounds)
            total_real += len(comp_ids)
            total_asst += sum(m)
            loss_masks.append(torch.tensor(m, dtype=torch.long))
        output["loss_mask"] = pad(loss_masks, padding_value=0)
        if not self._logged_mask_stats and total_real > 0 and is_global_main_process():
            self._logged_mask_stats = True
            frac = total_asst / total_real
            logger.info(
                f"[MultiTurnOfflineGRPO] Verified assistant-only loss_mask on first batch: "
                f"{total_asst}/{total_real} completion tokens supervised ({frac:.1%}); "
                f"{1.0 - frac:.1%} tool-output/template tokens masked out."
            )
        return output


class MultiTurnOfflineGRPOTrainer(OfflineGRPOTrainer):
    """OfflineGRPOTrainer with assistant-only `loss_mask` over multi-turn tool trajectories."""

    def __init__(
        self,
        *args,
        assistant_message_template: str = "<|turn>model\n",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        tokenizer: PreTrainedTokenizerBase = self.processing_class
        eos_token_ids = resolve_eos_token_ids(
            tokenizer, getattr(self.model, "config", None), getattr(self.model, "generation_config", None)
        )
        # Ensure Gemma 4's <|tool_response> stop token is always in eos_token_ids even if a merged
        # checkpoint's generation_config.json omitted it; otherwise tool outputs would leak into loss.
        tool_resp_id = tokenizer.convert_tokens_to_ids("<|tool_response>")
        if isinstance(tool_resp_id, int) and tool_resp_id >= 0 and tool_resp_id != tokenizer.unk_token_id:
            if tool_resp_id not in eos_token_ids:
                logger.warning(
                    f"[MultiTurnOfflineGRPO] Added <|tool_response> (id={tool_resp_id}) to eos_token_ids "
                    f"for Gemma 4 tool-output masking."
                )
                eos_token_ids = frozenset(set(eos_token_ids) | {tool_resp_id})
        response_token_ids = tokenize_response_template(assistant_message_template, tokenizer)
        span_bounds = resolve_span_bounds(tokenizer, response_token_ids, eos_token_ids)
        if span_bounds.injected_block is None:
            raise RuntimeError(
                f"[MultiTurnOfflineGRPO] Refusing to train: resolve_span_bounds returned injected_block=None "
                f"(marker={assistant_message_template!r}, eos_token_ids={sorted(eos_token_ids)}). "
                f"Tool-output tokens would NOT be masked out of the GRPO loss!"
            )
        if is_global_main_process():
            logger.info(
                f"[MultiTurnOfflineGRPO] Verified assistant-only collator: "
                f"marker={assistant_message_template!r} ({response_token_ids}), "
                f"eos_token_ids={sorted(eos_token_ids)}, span_bounds={span_bounds}"
            )
        self.data_collator = MultiTurnOfflineGRPODataCollator(
            pad_token_id=self.padding_value,
            response_token_ids=response_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )

    def _row_loss_token_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if "loss_mask" in batch:
            return batch["loss_mask"].sum(dim=1, dtype=torch.float32)
        return super()._row_loss_token_counts(batch)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        if self.parallelism_config.is_cp_mode:
            raise NotImplementedError("MultiTurnOfflineGRPOTrainer does not support CP mode")
        input_ids, attention_mask, logits_to_keep, vision_inputs = self._joined_rows(inputs)
        loss_mask = inputs.get("loss_mask", inputs["completion_attention_mask"])
        advantages = inputs["advantage"]
        if os.environ.get("HALO_POSITIVE_ONLY_ADVANTAGES", "0") == "1":
            advantages = torch.clamp(advantages, min=0.0)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs)

        ref_logps = None
        if self.beta != 0.0:
            if self._precompute_reference:
                ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                if ref_logps is None:
                    raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
            else:
                with torch.no_grad(), self._reference_policy() as reference:
                    ref_logps = self._get_per_token_logps(
                        reference, input_ids, attention_mask, logits_to_keep, vision_inputs
                    )

        per_token_loss, sample_values = self._token_objective(
            logps, advantages, ref_logps, self._live_min_log_prob
        )
        loss = offline_loss(
            per_token_loss,
            loss_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, loss_mask)
        return loss


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def main() -> None:
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="multiturn-offline-grpo",
        trainer_cls=MultiTurnOfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.conversation_field,
    )
    ds = alias_images_column(ds, args.images_field, str(args.dataset))
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Multi-Turn Offline GRPO")

    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=MultiTurnOfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    warn_if_reply_misses_generation_prompt(tokenizer)
    ds_processed = coordinated_map(
        ds,
        partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        **map_kwargs,
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]
    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": None},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=None,
        multimodal_rows=False,
    )
    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    assistant_marker = getattr(args, "assistant_message_template", None) or "<|turn>model\n"
    trainer = MultiTurnOfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=None,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        assistant_message_template=assistant_marker,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=False,
    )
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name="Multi-Turn Offline GRPO",
        extra_start_log=["modality: text", "masking: assistant-only (tool outputs masked)"],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
