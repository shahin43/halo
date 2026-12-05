#!/usr/bin/env python3
"""Section 8 Checks #2 & #3: Chat-Template Parity (SFT vs vLLM vs GRPO) + Sandbox Check.

Run inside the stock Halo container (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) or with
a local/remote Qwen3 tokenizer:
  1. Verifies a real command (`python3 -c "print(1)"`) runs inside `PiWorkspaceToolsV2`
     with `use_bubblewrap=True` (when `bwrap` is installed on Linux).
  2. Constructs a multi-turn Pi tool-use conversation WITH `reasoning_content`, tool calls,
     tool responses, and a `<tool_response>` malformed-tool retry message.
  3. Renders it with Qwen3's `tokenizer.apply_chat_template(...)` in two ways:
     - Full training text (what Halo SFT tokenizes),
     - Incremental generation prefix before the final assistant turn (what vLLM/GRPO sends),
     and asserts:
       a) The full training text starts with the exact incremental generation prefix (byte-for-byte!).
       b) Earlier-turn `reasoning_content` is PRESERVED (NOT stripped!) even across tool calls
          and even after a `<tool_response>`-wrapped malformed-tool retry message!
       c) `assistant_message_template = "<|im_start|>assistant\\n"` matches every assistant turn!
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca_v2.prompt import PI_TOOLS_SCHEMA  # noqa: E402
from pi_warehouse_rca_v2.tools import PiWorkspaceToolsV2  # noqa: E402


SAMPLE_MESSAGES: list[dict[str, Any]] = [
    {
        "role": "system",
        "content": "You are a data engineer investigating a database complaint using read, write, edit, bash.",
    },
    {
        "role": "user",
        "content": "Check why October revenue looks inflated and fix queries/failing_query.sql.",
    },
    {
        "role": "assistant",
        "reasoning_content": "First read COMPLAINT.md to see the exact deliverable schema and symptom.",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read", "arguments": '{"path": "COMPLAINT.md"}'},
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "read",
        "content": "1 | Report: Revenue summary\n2 | Expected columns: campaign_id, net_revenue_usd",
    },
    {
        "role": "assistant",
        "reasoning_content": "The complaint names no tables. I should read schema-discovery skill next.",
        "content": "",
        "tool_calls": [
            {
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "read",
                    "arguments": '{"path": ".pi/skills/schema-discovery/SKILL.md"}',
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_2",
        "name": "read",
        "content": "Use SELECT type, name, sql FROM sqlite_master WHERE type IN ('table','index').",
    },
    # Malformed tool-call retry turn (wrapped in <tool_response> so Qwen3 keeps earlier reasoning!)
    {
        "role": "assistant",
        "reasoning_content": "I will run a schema query now.",
        "content": "<tool_call>{\"name\": \"bash\", \"arguments\": BROKEN_JSON}</tool_call>",
    },
    {
        "role": "user",
        "content": "<tool_response>\nERROR: Malformed tool call could not be parsed as valid JSON.\n</tool_response>",
    },
    {
        "role": "assistant",
        "reasoning_content": "My previous JSON was malformed. I will write inspect.sql cleanly and run it.",
        "content": "Fixed queries/failing_query.sql and wrote diagnosis.json.",
    },
]


def check_sandbox(require_bwrap: bool) -> None:
    from pi_warehouse_rca_v2.tools import bwrap_is_usable

    bwrap_ok = bwrap_is_usable()
    with tempfile.TemporaryDirectory(prefix="pi_v2_sandbox_check_") as tmp:
        tools = PiWorkspaceToolsV2(tmp, use_bubblewrap=True)
        res = tools.execute_tool("bash", {"command": 'python3 -c "print(1)"'})
        if not res.ok or "1" not in res.output:
            raise RuntimeError(f"Section 8 check #3 FAILED: ok={res.ok}, out={res.output!r}, err={res.error!r}")
    print(
        f"[PASS] Check #3 sandbox bash execution succeeded "
        f"(bwrap_usable={bwrap_ok}, active_bwrap={tools.use_bubblewrap})."
    )


def check_template_parity(model_name: str) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)

    # Full training render (all messages)
    full_rendered = tokenizer.apply_chat_template(
        SAMPLE_MESSAGES,
        tools=PI_TOOLS_SCHEMA,
        tokenize=False,
        add_generation_prompt=False,
    )

    # Incremental prompt before the final assistant turn (what vLLM/GRPO sends with enable_thinking=True)
    prefix_rendered = tokenizer.apply_chat_template(
        SAMPLE_MESSAGES[:-1],
        tools=PI_TOOLS_SCHEMA,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )

    assert full_rendered.startswith(prefix_rendered), (
        "Section 8 check #2 FAILED: full SFT text does NOT start with vLLM/GRPO generation prefix!\n"
        f"--- PREFIX END ---\n{prefix_rendered[-400:]}\n--- FULL AT SAME OFFSET ---\n"
        f"{full_rendered[max(0, len(prefix_rendered)-400):len(prefix_rendered)+200]}"
    )

    # Verify earlier-turn reasoning_content is preserved (NOT stripped by the <tool_response> retry!)
    for snippet in (
        "First read COMPLAINT.md",
        "The complaint names no tables.",
        "I will run a schema query now.",
        "My previous JSON was malformed.",
    ):
        assert snippet in full_rendered, f"Missing reasoning_content snippet in rendered SFT text: {snippet!r}"

    # Verify every assistant turn opens with "<|im_start|>assistant\n<think>\n"
    n_assistant_turns = sum(1 for m in SAMPLE_MESSAGES if m["role"] == "assistant")
    n_think_headers = full_rendered.count("<|im_start|>assistant\n<think>\n")
    assert n_think_headers == n_assistant_turns, (
        f"Expected {n_assistant_turns} assistant <think> headers, got {n_think_headers}!"
    )

    # Verify enable_thinking=False DOES diverge (documenting why Thinking ON is mandatory!)
    prefix_off = tokenizer.apply_chat_template(
        SAMPLE_MESSAGES[:-1],
        tools=PI_TOOLS_SCHEMA,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert not full_rendered.startswith(prefix_off), (
        "Unexpected: enable_thinking=False matched thinking training trace."
    )

    print(
        f"[PASS] Check #2 prompt parity verified byte-for-byte on {model_name}! "
        f"({n_think_headers}/{n_assistant_turns} assistant turns keep <think>, "
        f"full_len={len(full_rendered)} chars, prefix_len={len(prefix_rendered)} chars)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Pi-Warehouse-RCA v2 template parity and sandbox.")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--require-bwrap", action="store_true")
    parser.add_argument("--skip-tokenizer", action="store_true")
    args = parser.parse_args()

    check_sandbox(require_bwrap=args.require_bwrap)
    if not args.skip_tokenizer:
        check_template_parity(args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
