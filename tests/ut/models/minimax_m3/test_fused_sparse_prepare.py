# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.models.minimax_m3.minimax_m3 import MiniMaxM3SparseAttention
from vllm_ascend.models.minimax_m3.msa_m3 import (
    AscendMiniMaxM3IndexerMetadata,
    AscendMiniMaxM3SparseMetadata,
    minimax_m3_fused_sparse_forward,
    minimax_m3_fused_sparse_forward_fake,
)


def make_layer():
    norm = SimpleNamespace(variance_epsilon=1e-6, weight=torch.zeros(128))
    return SimpleNamespace(
        use_dspark=False,
        use_pcp=False,
        indexer_proj=None,
        head_dim=128,
        idx_head_dim=128,
        rotary_emb=SimpleNamespace(is_neox_style=True, rotary_dim=64),
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
    )


@pytest.mark.parametrize(
    "unsupported",
    [None, "dtype", "cpu", "positions", "heads", "rope", "eps", "triton", "large_batch", "cache_dtype", "pcp"],
)
@pytest.mark.parametrize("use_dspark", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fusion_guard(unsupported, use_dspark, cache_dtype):
    layer = make_layer()
    layer.use_dspark = use_dspark
    layer.use_pcp = unsupported == "pcp"
    layer.kv_cache_torch_dtype = cache_dtype
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(4, 128))
    positions = torch.zeros(4, dtype=torch.int64)
    if unsupported == "dtype":
        hidden.dtype = torch.float16
    elif unsupported == "cpu":
        hidden.device.type = "cpu"
    elif unsupported == "positions":
        positions = positions.view(2, 2)
    elif unsupported == "heads":
        layer.idx_head_dim = 64
    elif unsupported == "rope":
        layer.rotary_emb.is_neox_style = False
    elif unsupported == "eps":
        layer.k_norm = SimpleNamespace(variance_epsilon=1e-5)
    elif unsupported == "large_batch":
        hidden.shape = (262145, 128)
    elif unsupported == "cache_dtype":
        layer.kv_cache_torch_dtype = torch.float8_e5m2
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", unsupported != "triton"):
        assert MiniMaxM3SparseAttention._can_fuse_sparse_prepare(layer, positions, hidden) == (unsupported is None)


def test_fused_forward_skips_materialized_prepare_and_insert():
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    qkv = torch.randn(4, 1536, dtype=torch.bfloat16)
    positions = torch.arange(4)
    layer = SimpleNamespace(
        dcp_overlap=False,
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(return_value=(qkv, None)),
        indexer_proj=None,
        _sparse_prepare=Mock(side_effect=AssertionError("separate prepare must not run")),
        q_size=1024,
        layer_name="layers.0.attn",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused:
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    layer.qkv_proj.assert_called_once_with(hidden)
    fused.assert_called_once_with(qkv, positions, output, layer.layer_name, None)
    assert output.shape == (4, 1024) and output.dtype == hidden.dtype
    layer._sparse_prepare.assert_not_called()


@pytest.mark.parametrize(
    "tokens, supported",
    [
        (512, True),
        (513, True),
        (8192, True),
        (32768, True),
        (65536, True),
        (131072, True),
        (262144, True),
        (262145, False),
    ],
)
def test_fusion_token_limit(tokens, supported):
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(tokens, 128))
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", True):
        assert (
            MiniMaxM3SparseAttention._can_fuse_sparse_prepare(make_layer(), torch.arange(tokens), hidden) == supported
        )


def test_separate_index_projection_uses_fusion_without_concatenation():
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    qkv = torch.randn(4, 1280, dtype=torch.bfloat16)
    index_qk = torch.randn(4, 256, dtype=torch.bfloat16)
    positions = torch.arange(4)
    layer = SimpleNamespace(
        dcp_overlap=False,
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(return_value=(qkv, None)),
        indexer_proj=Mock(return_value=(index_qk, None)),
        q_size=1024,
        layer_name="layers.0.attn",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with (
        patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused,
        patch("torch.cat", side_effect=AssertionError("projections must not be concatenated")),
    ):
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    layer.indexer_proj.assert_called_once_with(hidden)
    fused.assert_called_once_with(qkv, positions, output, layer.layer_name, index_qk)

    guard_layer = make_layer()
    guard_layer.indexer_proj = layer.indexer_proj
    hidden_meta = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(4, 128))
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", True):
        assert MiniMaxM3SparseAttention._can_fuse_sparse_prepare(guard_layer, positions, hidden_meta)


def test_fused_op_dummy_does_not_touch_cache():
    output = torch.ones(4, 1024)
    context = SimpleNamespace(attn_metadata=None, no_compile_layers={})
    with patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context", return_value=context):
        minimax_m3_fused_sparse_forward(torch.empty(4, 1536), torch.arange(4), output, "missing")
    assert torch.count_nonzero(output) == 0


def test_fused_op_routes_to_layer_and_fake_has_no_side_effects():
    layer = SimpleNamespace(_run_fused_sparse_attention=Mock())
    context = SimpleNamespace(attn_metadata={}, no_compile_layers={"layer": layer})
    qkv, positions, output = torch.empty(4, 1536), torch.arange(4), torch.ones(4, 1024)
    with patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context", return_value=context):
        minimax_m3_fused_sparse_forward(qkv, positions, output, "layer")
        minimax_m3_fused_sparse_forward_fake(qkv, positions, output, "layer")
    layer._run_fused_sparse_attention.assert_called_once_with(qkv, positions, output, None)
    assert torch.all(output == 1)


@pytest.mark.parametrize("use_dspark", [False, True])
def test_fused_cache_insert_precedes_indexer_and_attention(use_dspark):
    layer = make_layer()
    layer.use_dspark = use_dspark
    layer.layer_name = "main"
    layer.num_heads, layer.num_kv_heads, layer.num_idx_heads = 8, 1, 1
    layer.kv_cache = torch.empty(2, 4, 16, 1, 128)
    index_cache = torch.empty(4, 16, 128)
    order = []

    def run_indexer(query):
        order.append("index")
        return "topk"

    layer.indexer = Mock(side_effect=run_indexer)
    layer.indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=[index_cache], context_parallel_size=1)
    layer.impl = SimpleNamespace(forward=Mock(side_effect=lambda *args: order.append("attention")))
    layer._insert_kv = Mock(side_effect=AssertionError("duplicate cache insertion"))
    layer.rotary_emb.cos_sin_cache = torch.empty(32, 64)
    main_slots, index_slots = torch.tensor([3, -1, 8]), torch.tensor([7, 2, -1])
    context = SimpleNamespace(
        attn_metadata={
            "main": SimpleNamespace(slot_mapping=main_slots, num_actual_tokens=3),
            "index": SimpleNamespace(slot_mapping=index_slots),
        }
    )
    q, iq = torch.empty(4, 1024), torch.empty(4, 128)

    def run_kernel(*args, **kwargs):
        order.append("insert")
        return q, iq

    kernel = Mock(side_effect=run_kernel)
    module = SimpleNamespace(minimax_qknorm_rope_cache=kernel)
    with (
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache": module}),
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
    ):
        MiniMaxM3SparseAttention._run_fused_sparse_attention(layer, torch.empty(4, 1536), torch.arange(4), q)
    assert order == ["insert", "index", "attention"]
    assert kernel.call_args.args[10] is main_slots
    assert kernel.call_args.args[11] is index_slots
    assert kernel.call_args.args[12] == 3
    layer._insert_kv.assert_not_called()


@pytest.mark.parametrize("index_shards", [1, 4])
@pytest.mark.parametrize("local_tokens", [0, 2])
def test_pcp_exchanges_all_cache_rows_before_index_ownership(index_shards, local_tokens):
    module = "vllm_ascend.models.minimax_m3.minimax_m3"
    main_slots = torch.tensor([0 if local_tokens else -1, -1, 2, 3])
    index_slots = torch.tensor([4 if local_tokens else -1, -1, 6, 7])
    common = dict(
        seq_lens=torch.tensor([2]),
        max_seq_len=2,
        num_actual_tokens=local_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=int(local_tokens > 0),
        num_prefill_tokens=local_tokens,
    )
    metadata = {
        "main": AscendMiniMaxM3SparseMetadata(**common, slot_mapping=main_slots, pcp_kv_gather=True),
        "index": AscendMiniMaxM3IndexerMetadata(**common, slot_mapping=index_slots),
    }
    cache = torch.empty(2, 2, 4, 1, 4, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        layer_name="main",
        kv_cache=cache,
        num_kv_heads=1,
        head_dim=4,
        indexer=SimpleNamespace(
            index_cache=SimpleNamespace(prefix="index", kv_cache=cache[0], context_parallel_size=index_shards)
        ),
    )
    pcp = Mock(world_size=2)
    pcp.all_gather.side_effect = lambda rows, dim: torch.cat((rows, rows.flip(0)), dim=dim)
    key = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    with (
        patch(f"{module}.get_forward_context", return_value=SimpleNamespace(attn_metadata=metadata)),
        patch(f"{module}.get_pcp_group", return_value=pcp),
        patch(f"{module}.get_tp_group", return_value=SimpleNamespace(world_size=index_shards, rank_in_group=1)),
        patch(f"{module}.DeviceOperator.reshape_and_cache") as write_main,
        patch(f"{module}._scatter_index_cache") as write_full,
        patch("vllm_ascend.models.minimax_m3.ops.indexer_dcp.scatter_index_shard") as write_shard,
    ):
        MiniMaxM3SparseAttention._insert_kv(layer, key, key + 20, key + 40)
    pcp.all_gather.assert_called_once()
    gathered = key[[0, 1, 1, 0]]
    assert torch.equal(write_main.call_args.args[0].flatten(1), gathered)
    assert torch.equal(write_main.call_args.args[-1], main_slots)
    index_write = write_shard if index_shards > 1 else write_full
    assert torch.equal(index_write.call_args.args[1], gathered + 40)
    assert torch.equal(index_write.call_args.args[2], index_slots)
    if index_shards > 1:
        assert index_write.call_args.args[3:] == (index_shards, 1)


def test_overlap_forward_keeps_projections_inside_opaque_op():
    hidden, positions = torch.empty(4, 6144), torch.arange(4)
    layer = SimpleNamespace(
        dcp_overlap=True,
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(side_effect=AssertionError("projection escaped overlap op")),
        indexer_proj=Mock(side_effect=AssertionError("projection escaped overlap op")),
        q_size=2048,
        layer_name="main",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with patch.object(torch.ops.vllm, "minimax_m3_dcp_overlap_forward") as op:
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    op.assert_called_once_with(hidden, positions, output, "main")
    assert output.shape == (4, 2048)


def make_overlap_layer_and_context():
    norm = SimpleNamespace(weight=torch.zeros(128), variance_epsilon=1e-6)
    cache = SimpleNamespace(prefix="index", kv_cache=(torch.empty(2, 32, 128),))
    layer = SimpleNamespace(
        layer_name="main",
        num_idx_heads=1,
        idx_head_dim=128,
        num_heads=16,
        num_kv_heads=1,
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(32, 64)),
        kv_cache=(torch.empty(2, 128, 1, 128), torch.empty(2, 128, 1, 128)),
        qkv_proj=Mock(return_value=(torch.empty(4, 2304), None)),
        indexer_proj=Mock(return_value=(torch.empty(4, 256), None)),
        indexer=SimpleNamespace(
            index_cache=cache, impl=SimpleNamespace(decode_dcp=Mock(return_value=("topk", "counts")))
        ),
        impl=SimpleNamespace(forward=Mock()),
        _run_fused_sparse_attention=Mock(),
    )
    slots = torch.tensor([1, 2, 3])
    md = SimpleNamespace(num_prefills=0, num_decodes=3, num_decode_tokens=3, num_actual_tokens=3, slot_mapping=slots)
    return layer, SimpleNamespace(attn_metadata={"main": md, "index": md})


@pytest.mark.parametrize(("tp", "packed"), [(4, False), (2, True), (4, True), (8, True)])
def test_allgather_wait_follows_main_prepare_and_precedes_score_consumption(tp, packed):
    layer, context = make_overlap_layer_and_context()
    context.attn_metadata["index"].num_decode_tokens = 4
    layer.num_heads = 64 // tp
    layer.num_kv_heads = layer.num_idx_heads = max(1, 4 // tp)
    layer.q_size = layer.num_heads * 128
    layer.kv_size = layer.index_q_size = layer.num_idx_heads * 128
    main_width = layer.q_size + 2 * layer.kv_size
    index_width = layer.index_q_size + 128
    order = []
    projection = torch.empty(4, main_width + index_width if packed else main_width)
    layer.qkv_proj.side_effect = lambda _: (order.append("qkv_projection") or projection, None)
    if packed:
        layer.indexer_proj = None
    else:
        layer.indexer_proj.side_effect = lambda _: (
            order.append("index_projection") or torch.empty(4, index_width),
            None,
        )
    work = SimpleNamespace(wait=Mock(side_effect=lambda: order.append("wait")))
    gathered = torch.empty(3 * tp, layer.num_idx_heads, 128)
    layer.indexer.impl.decode_dcp.side_effect = lambda *a, **kw: (order.append("score") or "topk", "counts")
    layer.impl.forward.side_effect = lambda *a: order.append("attention")
    module = "vllm_ascend.ops.triton.msa.minimax_dcp_prepare"
    with (
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.get_tp_group",
            return_value=SimpleNamespace(world_size=tp, rank_in_group=tp - 1),
        ),
        patch(
            module + ".minimax_dcp_index_prepare",
            side_effect=lambda *a: order.append("index_prepare") or torch.empty(4, layer.index_q_size),
        ) as index_prepare,
        patch(
            module + ".minimax_dcp_main_prepare",
            side_effect=lambda *a: order.append("main_prepare") or torch.empty(4, layer.q_size),
        ) as main_prepare,
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.all_gather_async",
            side_effect=lambda *a: (order.append("gather") or gathered, work),
        ) as gather,
    ):
        MiniMaxM3SparseAttention._run_dcp_overlap(
            layer, torch.empty(4, 6144), torch.arange(4), torch.empty(4, layer.q_size)
        )
    if packed:
        assert order[:3] == ["qkv_projection", "index_prepare", "gather"]
        main_qkv, index_qk = main_prepare.call_args.args[0], index_prepare.call_args.args[0]
        assert main_qkv.shape == (4, main_width) and index_qk.shape == (4, index_width)
        assert main_qkv.data_ptr() == projection.data_ptr()
        assert index_qk.data_ptr() == projection[:, main_width:].data_ptr()
        assert main_qkv.stride() == index_qk.stride() == projection.stride()
    else:
        assert order[:4] == ["index_projection", "index_prepare", "gather", "qkv_projection"]
    assert order[-4:] == ["main_prepare", "wait", "score", "attention"]
    layer.qkv_proj.assert_called_once()
    # Padding queries are excluded from communication, while main prepare retains them.
    assert gather.call_args.args[0].shape == (3, layer.num_idx_heads, 128)
    query, metadata = layer.indexer.impl.decode_dcp.call_args.args
    assert query.shape == (tp, 3, layer.num_idx_heads, 128) and query.data_ptr() == gathered.data_ptr()
    assert metadata is context.attn_metadata["index"]
    work.wait.assert_called_once()


@pytest.mark.parametrize("mode", ["prefill", "mixed", "empty", "profile"])
@pytest.mark.parametrize("packed", [False, True])
def test_non_decode_batches_keep_original_fused_path(mode, packed):
    layer, context = make_overlap_layer_and_context()
    if packed:
        layer.qkv_proj.return_value = (torch.empty(4, 2560), None)
        layer.indexer_proj = None
    md = context.attn_metadata["index"]
    if mode in ("prefill", "mixed"):
        md.num_prefills = 1
    if mode in ("prefill", "empty"):
        md.num_decodes = 0
    if mode == "profile":
        context.attn_metadata = None
    output = torch.ones(4, 2048)
    with (
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.all_gather_async",
            side_effect=AssertionError("unexpected gather"),
        ),
    ):
        MiniMaxM3SparseAttention._run_dcp_overlap(layer, torch.empty(4, 6144), torch.arange(4), output)
    layer.qkv_proj.assert_called_once()
    if not packed:
        layer.indexer_proj.assert_called_once()
    if mode == "profile":
        assert torch.count_nonzero(output) == 0
        layer._run_fused_sparse_attention.assert_not_called()
    else:
        layer._run_fused_sparse_attention.assert_called_once()
        qkv, _, _, index_qk = layer._run_fused_sparse_attention.call_args.args
        assert qkv is layer.qkv_proj.return_value[0]
        assert index_qk is (None if packed else layer.indexer_proj.return_value[0])
