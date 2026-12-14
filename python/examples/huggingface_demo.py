"""Small, opt-in Hugging Face demo for Moyuan.

The memory layer stays useful without a model. Install ``.[hf]`` to enable
``transformers`` and set ``MOYUAN_MODEL_ID`` to a model you are licensed to
use. This example is intentionally a script rather than a web service so that
identity and transport boundaries remain visible.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from moyuan import HumanMessage, MemoryService


def main() -> None:
    root = Path(os.environ.get("MOYUAN_DEMO_HOME", ".moyuan-demo"))
    root.mkdir(parents=True, exist_ok=True)
    service = MemoryService(root / "memory.db")
    service.start()
    scope, author = "hf-demo", "local-user"
    try:
        service.ingest(HumanMessage(
            event_id="demo-1", scope=scope, author=author,
            text="我喜欢用中文讨论人工智能。", at=time.time(), session="demo"))
        # The standard-library curator is asynchronous; process one item so
        # the example is deterministic when run in CI or a fresh checkout.
        service.process_one()
        context = service.context(scope, author, "我们之前聊过什么？")

        prompt = (
            "你是一个尊重隐私的助手。只根据给定记忆回答，不要编造。\n"
            f"记忆：\n{context.text}\n\n用户问题：我们之前聊过什么？"
        )
        try:
            from transformers import pipeline  # optional dependency
        except ImportError:
            print("[offline] 未安装 transformers，已输出可直接交给模型的 prompt：")
            print(prompt)
            return

        model_id = os.environ.get("MOYUAN_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
        device = os.environ.get("MOYUAN_MODEL_DEVICE", "auto")
        placement = {"device_map": "auto"} if device == "auto" else {"device": device}
        generator = pipeline(
            "text-generation", model=model_id,
            **placement,
        )
        output = generator(prompt, max_new_tokens=256, do_sample=False)
        print(output[0].get("generated_text", output[0]))
    finally:
        service.shutdown()


if __name__ == "__main__":
    main()
