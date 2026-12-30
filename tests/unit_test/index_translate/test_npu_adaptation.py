# SPDX-License-Identifier: Apache-2.0
"""NPU platform adaptation tests for Index-Translate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend

import sglang_omni.models.index_translate.config as config_module
import sglang_omni.models.index_translate.stages as stages_module
from sglang_omni.models.index_translate.config import IndexTranslatePipelineConfig
from sglang_omni.models.index_translate.stages import TranslationEngine

MODEL = "IndexTeam/Index-Translate-omni-2B"


def use_platform(monkeypatch, device_type):
    platform = SimpleNamespace(
        device_type=device_type,
        is_npu=lambda: device_type == "npu",
        is_cuda=lambda: device_type == "cuda",
    )
    monkeypatch.setattr(config_module, "current_platform", platform)
    monkeypatch.setattr(stages_module, "current_platform", platform)


@pytest.mark.parametrize(
    ("device", "tp_size", "env_defaults", "queue", "task_queue"),
    [
        ("npu", 1, None, "1", None),
        ("npu", 1, {"PER_STREAM_QUEUE": "0"}, "0", None),
        ("npu", 2, None, "1", "0"),
        ("npu", 2, {"TASK_QUEUE_ENABLE": "1"}, "1", "1"),
        ("cuda", 1, None, None, None),
    ],
)
def test_stage_env_defaults(
    monkeypatch, device, tp_size, env_defaults, queue, task_queue
):
    use_platform(monkeypatch, device)
    config = IndexTranslatePipelineConfig(
        model_path=MODEL, env_defaults=env_defaults or {}
    )
    config.stage_named("translate").tp_size = tp_size
    env = config.resolved_stage_env_defaults("translate")
    assert (env.get("PER_STREAM_QUEUE"), env.get("TASK_QUEUE_ENABLE")) == (
        queue,
        task_queue,
    )
    assert device != "npu" or "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND" not in env


@pytest.mark.parametrize(
    ("is_npu", "decode", "prefill", "queue", "task_queue", "tp_size", "valid"),
    [
        (True, "FULL", "BREAKABLE", "1", None, 1, True),
        (True, "FULL", "BREAKABLE", None, None, 1, False),
        (True, "DISABLED", "DISABLED", None, None, 1, True),
        (False, "FULL", "BREAKABLE", None, None, 1, True),
        (True, "FULL", "BREAKABLE", "1", "0", 2, True),
        (True, "FULL", "BREAKABLE", "1", None, 2, False),
        (True, "FULL", "BREAKABLE", "0", "0", 2, False),
    ],
)
def test_graph_startup_requires_per_stream_queue(
    monkeypatch, is_npu, decode, prefill, queue, task_queue, tp_size, valid
):
    use_platform(monkeypatch, "cuda")
    monkeypatch.setattr(stages_module.current_platform, "is_npu", lambda: is_npu)
    for key, value in [("PER_STREAM_QUEUE", queue), ("TASK_QUEUE_ENABLE", task_queue)]:
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(
        stages_module.AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda self, server_args: None,
    )
    ns = SimpleNamespace
    graph = ns(
        decode=ns(backend=getattr(CudaGraphBackend, decode), max_bs=1, bs=[1]),
        prefill=ns(backend=getattr(CudaGraphBackend, prefill)),
    )
    monkeypatch.setattr(
        stages_module,
        "resolved_view",
        lambda _: ns(
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            cuda_graph_config=graph,
            tp_size=tp_size,
        ),
    )
    validate = TranslationEngine().validate_before_infrastructure
    if valid:
        validate(ns())
    else:
        with pytest.raises(ValueError, match="PER_STREAM_QUEUE"):
            validate(ns())
