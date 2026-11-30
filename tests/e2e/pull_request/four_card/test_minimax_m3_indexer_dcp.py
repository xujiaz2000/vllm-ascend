# SPDX-License-Identifier: Apache-2.0
"""HCCL query AllGather, score MAX ReduceScatter and graph replay for compact M3 index keys."""

from datetime import timedelta
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

from tests.e2e.conftest import wait_until_npu_memory_free


def _worker(rank, size, rendezvous, capture):
    import vllm_ascend.ops  # noqa: F401
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_minimax_m3_indexer_dcp import (
        assert_fp16_scores_accurate,
        torch_index_score_reference,
    )
    from vllm_ascend.distributed.utils import all_gather_async
    from vllm_ascend.models.minimax_m3.ops.indexer_dcp import index_shard_scores, reduce_scatter_index_scores

    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=rendezvous, rank=rank, world_size=size, timeout=timedelta(seconds=180))
    group = SimpleNamespace(world_size=size, device_group=dist.group.WORLD)

    def run(local_query, local_keys, table, lengths, query_len):
        gathered, work = all_gather_async(local_query, group)
        work.wait()
        rank_major_query = gathered.view(size, *local_query.shape)
        scores = index_shard_scores(rank_major_query, local_keys, table, lengths, query_len, size, rank)
        return reduce_scatter_index_scores(scores, group)

    try:
        for context, query_len in [(601, 1), (131077, 1), (601, 8)]:
            torch.manual_seed(71)
            blocks = (context + 127) // 128
            full = torch.randn(blocks + 3, 128, 128, dtype=torch.bfloat16, device="npu")
            table = torch.stack([torch.randperm(blocks + 3, device="npu")[:blocks] for _ in range(3)]).int()
            lengths = torch.tensor([context, context - 37, 0], dtype=torch.int32, device="npu")
            query = torch.randn(3 * query_len, 4, 128, dtype=torch.bfloat16, device="npu")
            # MiniMax has four distinct index heads; TP8 gives each pair of
            # adjacent ranks one replica, but each rank owns different keys.
            local_heads = max(1, query.shape[1] // size)
            first_head = rank * query.shape[1] // size
            local_query = query[:, first_head : first_head + local_heads].contiguous()
            local_keys = full[:, rank::size].contiguous()
            run_case = partial(run, local_query, local_keys, table, lengths, query_len)

            expected = torch_index_score_reference(query, full, table, lengths, query_len)
            expected = expected[first_head : first_head + local_heads]
            actual = run_case()
            assert_fp16_scores_accurate(actual, expected)
            if capture:
                run_case()
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    replayed = run_case()
                local_query.zero_()
                graph.replay()
                torch.npu.synchronize()
                assert_fp16_scores_accurate(replayed, expected.masked_fill(expected.isfinite(), 0))
                del graph
    finally:
        dist.destroy_process_group()


@wait_until_npu_memory_free()
@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("capture", [False, True])
def test_compact_indexer_hccl_scores_and_graphs(size, capture, tmp_path):
    rendezvous = (tmp_path / "store").resolve().as_uri()
    mp.spawn(_worker, args=(size, rendezvous, capture), nprocs=size, join=True)
