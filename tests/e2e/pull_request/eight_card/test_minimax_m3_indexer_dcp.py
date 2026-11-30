# SPDX-License-Identifier: Apache-2.0
"""Exercise replicated MiniMax index query heads across eight TP owners."""

import torch.multiprocessing as mp

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.four_card.test_minimax_m3_indexer_dcp import _worker


@wait_until_npu_memory_free()
def test_tp8_indexer_hccl_scores_and_graphs(tmp_path):
    rendezvous = (tmp_path / "store").resolve().as_uri()
    mp.spawn(_worker, args=(8, rendezvous, True), nprocs=8, join=True)
