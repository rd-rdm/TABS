import torch

from conformer_benchmark.model.historical.models import ConformerConfig, MHSAwithQS


def test_query_scaler_layout_fix_is_bitwise_equal_on_cpu() -> None:
    torch.manual_seed(7)
    config = ConformerConfig(
        vocab_size=32,
        encoder_dim=16,
        num_attention_heads=4,
        num_encoder_layers=1,
    )
    module = MHSAwithQS(config)
    original = module.in_proj_weight[: module.embed_dim]
    qs_input = original.view(
        module.num_heads, module.embed_dim // module.num_heads, -1
    ).transpose(1, 2)
    expected = module.qs(qs_input).transpose(1, 2).reshape_as(original)
    actual = module._scaled_in_proj_weight()  # pylint: disable=protected-access
    assert torch.equal(actual[: module.embed_dim], expected)
    assert torch.equal(actual[module.embed_dim :], module.in_proj_weight[module.embed_dim :])

