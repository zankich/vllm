# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest

from vllm.config import reasoning
from vllm.config.reasoning import ReasoningConfig
from vllm.tokenizers.mistral import MistralTokenizer

MODEL = os.environ.get("TEST_MISTRAL_REASONING_MODEL", "mistralai/Magistral-Small-2509")


@pytest.fixture(scope="module")
def tokenizer() -> MistralTokenizer:
    return MistralTokenizer.from_pretrained(MODEL)


@pytest.mark.parametrize("wrap_up", ["", "\n\nTime to answer.\n\n"])
def test_mistral_markers_use_special_token_ids(monkeypatch, tokenizer, wrap_up):
    monkeypatch.setattr(
        reasoning, "cached_tokenizer_from_config", lambda model_config: tokenizer
    )
    vocab = tokenizer.get_vocab()
    config = ReasoningConfig(
        reasoning_parser="mistral",
        reasoning_end_str=f"{wrap_up}[/THINK]" if wrap_up else "",
    )

    config.initialize_token_ids(model_config=None)

    text_ids = tokenizer.encode(wrap_up, add_special_tokens=False) if wrap_up else []
    assert config.enabled
    assert config.reasoning_start_token_ids == [vocab["[THINK]"]]
    assert config.natural_reasoning_end_token_ids == [vocab["[/THINK]"]]
    assert config.reasoning_end_token_ids == [*text_ids, vocab["[/THINK]"]]
