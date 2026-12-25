import torch
import pytest

from qwen_tts.core.models.configuration_qwen3_tts import (
    Qwen3TTSTalkerCodePredictorConfig,
    Qwen3TTSTalkerConfig,
)
from qwen_tts.core.models.modeling_qwen3_tts import (
    Qwen3TTSTalkerCodePredictorModelForConditionalGeneration,
)


def _tiny_predictor():
    predictor_config = Qwen3TTSTalkerCodePredictorConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        num_code_groups=4,
        layer_types=["full_attention"],
        attention_dropout=0.0,
    )
    talker_config = Qwen3TTSTalkerConfig(
        code_predictor_config=predictor_config,
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_code_groups=4,
        text_hidden_size=16,
    )
    model = Qwen3TTSTalkerCodePredictorModelForConditionalGeneration(
        predictor_config, talker_config
    )
    return model.eval()


def test_fast_codebook_loop_matches_legacy_greedy_tokens():
    torch.manual_seed(1234)
    predictor = _tiny_predictor()
    inputs = torch.randn(2, 2, 16)

    with torch.inference_mode():
        legacy = predictor.generate(
            inputs_embeds=inputs,
            max_new_tokens=3,
            do_sample=False,
            output_hidden_states=True,
            return_dict_in_generate=True,
        ).sequences
        fast = predictor.generate_codebooks(
            inputs_embeds=inputs,
            do_sample=False,
            top_k=50,
            top_p=1.0,
            temperature=1.0,
        )

    assert torch.equal(fast, legacy)


def test_fast_codebook_loop_is_seed_reproducible_when_sampling():
    predictor = _tiny_predictor()
    inputs = torch.randn(1, 2, 16)

    torch.manual_seed(99)
    first = predictor.generate_codebooks(
        inputs_embeds=inputs,
        do_sample=True,
        top_k=8,
        top_p=0.9,
        temperature=0.8,
    )
    torch.manual_seed(99)
    second = predictor.generate_codebooks(
        inputs_embeds=inputs,
        do_sample=True,
        top_k=8,
        top_p=0.9,
        temperature=0.8,
    )
    assert torch.equal(first, second)


def test_fast_codebook_loop_reports_half_precision_nonfinite_layer():
    predictor = _tiny_predictor().half()
    predictor.lm_head[0].weight.data.fill_(float("inf"))
    inputs = torch.randn(1, 2, 16, dtype=torch.float16)

    with pytest.raises(FloatingPointError, match="codebook 0.*float16"):
        predictor.generate_codebooks(
            inputs_embeds=inputs,
            do_sample=False,
            top_k=50,
            top_p=1.0,
            temperature=1.0,
        )
