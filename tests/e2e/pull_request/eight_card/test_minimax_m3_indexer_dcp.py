# SPDX-License-Identifier: Apache-2.0
"""Exercise replicated MiniMax index query heads across eight TP owners."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.four_card.test_minimax_m3_indexer_dcp import _worker


@wait_until_npu_memory_free()
def test_tp8_indexer_hccl_scores_and_graphs(tmp_path):
    rendezvous = (tmp_path / "store").resolve().as_uri()
    mp.spawn(_worker, args=(8, rendezvous, True), nprocs=8, join=True)


def _overlap_worker(rank, rendezvous):
    from vllm_ascend.models.minimax_m3 import minimax_m3
    from vllm_ascend.models.minimax_m3.ops.indexer_dcp import index_shard_scores, reduce_scatter_index_scores
    from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import index_decode_topk_fused

    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=rendezvous, rank=rank, world_size=8, timeout=timedelta(seconds=180))
    try:
        torch.manual_seed(72)
        group = SimpleNamespace(world_size=8, rank_in_group=rank, device_group=dist.group.WORLD)
        hidden = torch.randn(4, 512, device="npu", dtype=torch.bfloat16)
        weight = torch.randn(512, 384, device="npu", dtype=torch.bfloat16)
        index_qk = torch.randn(4, 5 * 128, device="npu", dtype=torch.bfloat16)
        cache = torch.randn(16, 16, 128, device="npu", dtype=torch.bfloat16)
        positions = torch.arange(4, device="npu", dtype=torch.int32)
        slots = 2047 - positions
        lengths = slots + 1
        table = torch.arange(16, device="npu", dtype=torch.int32).repeat(4, 1)
        metadata = SimpleNamespace(num_actual_tokens=4, num_prefills=0, num_decodes=4, slot_mapping=slots)
        main_kv = hidden.new_empty((4, 128))

        def indexer(query, before_reduce):
            scores = index_shard_scores(query.view(4, 4, 128), cache, table, lengths, 1, 8, rank)
            before_reduce()
            local = reduce_scatter_index_scores(scores, group)
            ids, counts = index_decode_topk_fused(local, lengths - 1, 1, 2, 16, sort_indices=True)
            return ids, None, counts

        # Consume both streams' products immediately, as main sparse attention does.
        def consume(layer, query, kv, topk, output):
            ids, _, counts = topk
            output[:, :128].copy_(query + kv)
            output[:, 128:130].copy_(ids[0])
            output[:, 130].copy_(counts[0])

        layer = SimpleNamespace(
            indexer=SimpleNamespace(index_cache=SimpleNamespace(prefix="index", kv_cache=cache), impl=indexer),
            layer_name="main",
            idx_head_dim=128,
            index_q_size=512,
            kv_cache=main_kv,
            impl=SimpleNamespace(forward=consume),
            qkv_proj=lambda h: (h @ weight, None),
            _prepare_main_qkv=lambda p, packed: packed.chunk(3, dim=-1),
            _write_main_kv=lambda k, v, s: main_kv.copy_(k + v),
            _prepare_index_qk=lambda p, q, k: (q, k),
        )

        def run():
            output = hidden.new_empty((4, 131))
            minimax_m3.MiniMaxM3SparseAttention._run_indexer_dcp_forward(
                layer, hidden, positions, index_qk, output, {"index": metadata, "main": metadata}
            )
            return output

        with patch.object(minimax_m3, "get_tp_group", return_value=group):
            with patch.object(minimax_m3, "attention_calculation_stream", torch.npu.current_stream):
                reference = run()
            torch.testing.assert_close(run(), reference, rtol=0, atol=0)
            g = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(g):
                captured = run()
            for _ in range(2):
                hidden.neg_()
                index_qk.neg_()
                g.replay()
                with patch.object(minimax_m3, "attention_calculation_stream", torch.npu.current_stream):
                    reference = run()
                torch.testing.assert_close(captured, reference, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@wait_until_npu_memory_free()
def test_tp8_decoder_qkv_and_indexer_streams_match_serial(tmp_path):
    mp.spawn(_overlap_worker, args=((tmp_path / "store").resolve().as_uri(),), nprocs=8, join=True)
