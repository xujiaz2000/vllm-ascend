# MiniMax M3 Indexer context sharding

MiniMax sparse attention stores one BF16 Index K vector per token. With Indexer sharding,
TP rank `r` stores offsets `r, r + TP, ...` within each logical 128-token page. Each rank
has a physical cache of shape `[pages, 128 / TP, 128]`. PCP ranks exchange prepared rows
before the writer applies TP ownership.

| Operation | Inputs and result |
| --- | --- |
| `scatter_index_shard` | Writes BF16 rows to the owning rank's cache in place. Negative slots and rows assigned to other ranks leave the cache unchanged. |
| `plan_prefill_index_gather`, `gather_index_shards` | Select pages used by the active requests, gather their shards across TP and return complete pages for CANN prefill scoring. |
| `index_shard_scores` | Takes gathered queries, compact keys, a block table and sequence lengths. Computes a causal maximum for each head, query and logical page and returns FP16 scores. |
| `reduce_scatter_index_scores` | Reduces block scores with MAX over the TP group and returns scores for the local Indexer heads. The normal TopK stage selects logical block IDs. |

The scorer handles one or more query tokens per decode request and graph padding. For TP8,
the four distinct Indexer query heads occupy eight rank slots, with adjacent rank pairs
holding the same head. ReduceScatter returns one head to each rank.

The synchronous implementation derives from [vllm-ascend PR #21669](https://github.com/vllm-project/vllm-ascend/pull/21669).
The single-card tests check scattered keys against an interleaved reference and compare block scores
against an independent reference. Distributed tests check HCCL AllGather and MAX ReduceScatter
with eager execution and graph replay.
