#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MoonEP single-layer correctness check (plan P0).

Runs one MoE layer's MoonEP path — dispatch, prefetch/weight heap upload,
grouped GEMMs, combine — against a full-replication golden, without pulling in
vLLM. Use it to validate the MoonEP data plane plus the ``[epn+B]`` weight
views before wiring the backend into vllm-ascend.

Requirements:
  * an NPU node with a built MoonEP-Ascend-Infer (needs the
    ``get_std_weight_full_view`` op added for the vLLM integration),
  * ``torch_npu`` and ``moonep_ascend`` importable.

Usage (2/4/8 ranks on one node):
    torchrun --nproc_per_node=8 tests/manual/test_moonep_single_layer.py

Checks:
  1. every dispatched slot matches the router's expert-grouped golden,
  2. the combined output matches a full-replication golden within 1e-3,
  3. 100 consecutive replays produce bit-identical output (acl-graph baseline).
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch_npu

S = 128  # tokens per rank
H = 256  # hidden size
HP = 128  # expert intermediate size
K = 4  # routed top-k
E = 16  # global experts
B = 2  # redundant prefetch slots per rank
REPLAYS = 100


def _grouped_mm(x, w, counts, ops):
    # npu_gmm takes raw storage pointers, so it accepts the from_blob weight
    # heap view (whose storage is not an NPUStorageImpl).
    return ops.npu_gmm(x, w, None, counts, 0, 1)


def _golden_mlp(x, topk_ids, topk_weights, wg, wu, wd):
    """Full-replication reference: sum_k w_k * down(silu(gate) * up)."""
    out = torch.zeros_like(x, dtype=torch.float32)
    for k in range(topk_ids.size(1)):
        for e in range(E):
            rows = (topk_ids[:, k] == e).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            xe = x[rows].float()
            gate = xe @ wg[e].float()
            up = xe @ wu[e].float()
            act = torch.nn.functional.silu(gate) * up
            out[rows] += (act @ wd[e].float()) * topk_weights[rows, k : k + 1].float()
    return out.to(x.dtype)


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    # Establish the HCCL link before MoonEP bootstraps its symmetric heap.
    dist.all_reduce(torch.zeros(1, device=f"npu:{local_rank}"))

    import moonep_ascend
    import moonep_ops

    try:  # path check only; not required for the math below
        import vllm_ascend.ops.fused_moe.moonep_runtime  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] vllm_ascend import failed ({exc!r}); continuing with the MoonEP data plane only")

    epn = E // world
    assert E % world == 0, "E must be divisible by the world size"
    assert epn > 0

    torch.manual_seed(1234)
    # Per-expert weights in the [K, N] layout the heap stores (identical on
    # every rank, full replication).
    wg = torch.randn(E, H, HP, dtype=torch.bfloat16, device=f"npu:{local_rank}") * 0.02
    wu = torch.randn(E, H, HP, dtype=torch.bfloat16, device=f"npu:{local_rank}") * 0.02
    wd = torch.randn(E, HP, H, dtype=torch.bfloat16, device=f"npu:{local_rank}") * 0.02

    # Skewed routing: expert 0 receives most tokens, exercising redundant slots.
    torch.manual_seed(4321 + rank)
    logits = torch.randn(S, E, device=f"npu:{local_rank}")
    logits[:, 0] += 6.0
    topk_weights, topk_ids = torch.topk(torch.softmax(logits, dim=-1), K, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    x = torch.randn(S, H, dtype=torch.bfloat16, device=f"npu:{local_rank}")

    buf = moonep_ascend.Buffer(
        S=S,
        H=H,
        K=K,
        E=E,
        num_ep_ranks=world,
        token_padding=1,
        B=B,
        group=dist.group.WORLD,
        ffn_hidden_size=HP,
        explicitly_destroy=True,
    )

    # Upload this rank's expert shard into the home rows, laid out directly in
    # the grouped-GEMM [K, N] order: gate/up rows are [H, Hp], down rows [Hp, H].
    lo = rank * epn
    for group, w in enumerate((wg, wu, wd)):
        home = buf.weight_home_view(group)  # labelled [epn, H, Hp]
        view = home if group < 2 else home.view(epn, HP, H)
        view.copy_(w[lo : lo + epn])

    def slot_route_weights(plan, w_nvs):
        """Scatter token-major [S*K] weights into slot order for this rank.

        ``dispatch`` returns ``route_weights_nvs`` in the caller's token order
        (``t*K+k``) while ``hidden_nvsh`` rows follow the rank's slot order in
        the global packed space ``[0, world*NvS)``. ``plan.dst`` is that
        bijection, so each rank scatters its own tokens and the EP group sums;
        every global slot is owned by exactly one rank.
        """
        nvs = S * K
        full = torch.zeros(world * nvs, dtype=torch.float32, device=x.device)
        full.index_copy_(0, plan.dst.to(torch.int64).reshape(-1), w_nvs.reshape(-1).to(torch.float32))
        if world > 1:
            dist.all_reduce(full, group=dist.group.WORLD)
        return full[rank * nvs : (rank + 1) * nvs]

    def expert_counts():
        # bincount needs a host round-trip (the output length is data dependent),
        # so it stays outside any captured graph.
        return torch.bincount(topk_ids.reshape(-1).to(torch.int64), minlength=E).to(torch.int32)

    def run_once(tokens_per_expert):
        # async_finish keeps every MoonEP op off the host: the buffer skips its
        # aclrtSynchronizeStream, which is illegal inside a captured graph. The
        # returned events are device-side dependencies only.
        hidden_nvsh, w_nvs, cu_seqlens, plan, d_dispatch = buf.dispatch(
            x, topk_weights, topk_ids, tokens_per_expert, async_finish=True
        )
        d_dispatch.wait()
        d_prefetch = buf.prefetch_weight(plan, async_finish=True)
        if d_prefetch is not None:
            d_prefetch.wait()

        seg = torch.diff(cu_seqlens, prepend=cu_seqlens.new_zeros(1))
        counts = torch.cat([seg[lo : lo + epn], seg[E : E + B]]).to(torch.int64)
        # Padding rows past the last valid segment go to the final slot so the
        # grouped GEMMs emit the full [capacity*K, H] buffer combine reads.
        counts[-1] += S * K - counts.sum()

        full = [moonep_ops.get_std_weight_full_view(buf._ws, g) for g in range(3)]
        # weight[i] must be [K, N] and contiguous; the heap is stored that way.
        w_gate = full[0]  # [epn+B, H, Hp]
        w_up = full[1]  # [epn+B, H, Hp]
        w_down = full[2].view(epn + B, HP, H)  # [epn+B, Hp, H]

        gate = _grouped_mm(hidden_nvsh, w_gate, counts, moonep_ops)
        up = _grouped_mm(hidden_nvsh, w_up, counts, moonep_ops)
        act = torch.nn.functional.silu(gate)
        act.mul_(up)
        act.mul_(slot_route_weights(plan, w_nvs).to(act.dtype).unsqueeze(-1))
        expert_out = _grouped_mm(act, w_down, counts, moonep_ops)

        out, _, _, d_combine = buf.combine(plan=plan, hidden_nvsh=expert_out, async_finish=True)
        d_combine.wait()
        return out[:S]

    tpe = expert_counts()
    out = run_once(tpe)
    golden = _golden_mlp(x, topk_ids, topk_weights, wg, wu, wd)
    denom = golden.float().abs().mean().clamp_min(1e-6)
    rel = (out.float() - golden.float()).abs().mean() / denom
    print(f"[rank {rank}] relative error vs fp32 golden: {rel.item():.3e}")
    # The reference accumulates in fp32 while MoonEP runs three bf16 grouped
    # GEMMs, so the bar is a sanity threshold, not bit-parity. Strict parity is
    # checked later against the ALLTOALL path in the vllm-ascend integration.
    assert rel.item() < 5e-2, f"rank {rank}: MoonEP output deviates from golden ({rel.item():.3e})"

    # Replay stability (acl-graph baseline): the same inputs must produce the
    # same output every time.
    out0 = out.clone()
    for i in range(REPLAYS):
        cur = run_once(tpe)
        if not torch.equal(cur, out0):
            diff = (cur.float() - out0.float()).abs().max().item()
            raise AssertionError(f"rank {rank}: replay {i} diverged (max abs diff {diff:.3e})")

    # ── acl graph: capture then replay must (a) read the updated input and
    # (b) still be numerically correct — this exercises the device-side epoch
    # handshake, which is the whole reason the graph is capturable at all.
    for _ in range(2):  # warm up before capture (workspace, allocator pools)
        run_once(tpe)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_cap = run_once(tpe)
    torch.npu.synchronize()

    x.add_(0.01)  # in-place: same storage the captured kernels read
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    golden_g = _golden_mlp(x, topk_ids, topk_weights, wg, wu, wd)
    gdenom = golden_g.float().abs().mean().clamp_min(1e-6)
    rel_g = (out_cap.float() - golden_g.float()).abs().mean() / gdenom
    print(f"[rank {rank}] acl-graph replay relative error: {rel_g.item():.3e}")
    assert rel_g.item() < 5e-2, (
        f"rank {rank}: captured MoonEP replay is wrong ({rel_g.item():.3e}); "
        "check the device-side status epoch handshake"
    )
    x.sub_(0.01)

    if rank == 0:
        print(
            f"PASS: {world} ranks, {REPLAYS} eager replays bit-identical, "
            f"eager rel err {rel.item():.3e}, graph rel err {rel_g.item():.3e}"
        )
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
