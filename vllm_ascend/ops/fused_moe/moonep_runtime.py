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
"""MoonEP balanced-EP runtime for vllm-ascend.

MoonEP keeps the per-rank token count static (``NvS = S x K``) regardless of
router skew by planning a few dynamically redundant experts and prefetching
their weights before expert compute. This module owns the pieces shared by all
MoE layers:

* one process-wide ``moonep_ascend.Buffer`` shared by every MoE layer (a second
  Buffer cannot be initialised on top of the first shmem session anyway). The
  inference layout (``moonep.num_layers > 0``) gives each layer its own home
  slice in an out-of-heap VMM window, so each shard lands in the home exactly
  once (at load time) and forward only switches the base address.
  ``num_layers=0`` keeps the training layout: one shared in-heap home segment,
  re-uploaded on every layer switch,
* the inference weight home: two projections stored byte-identical to vLLM's
  ``w13_weight`` (``[epn+B, H, 2Hp]``, ``[K, N]``) and ``w2_weight``
  (``[epn+B, Hp, H]``), with the parameters bound to the home rows so the
  loader writes straight into the window (``moonep_bind_home_weights``),
* the planner-derived local segment counts used by grouped GEMM.

Nothing here touches the NPU at import time: buffers, heaps and uploads are
created lazily on the first forward.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.logger import logger

from vllm.distributed.parallel_state import get_ep_group

from vllm_ascend.ascend_config import (
    get_ascend_config,
    resolve_moonep_buckets,
    resolve_moonep_layer_dtypes,
    resolve_moonep_num_layers,
)

_MOONEP_MODULE: Any = None
_MOONEP_IMPORT_ERROR: BaseException | None = None


def _import_moonep() -> Any:
    """Import ``moonep_ascend`` once, caching the failure reason."""
    global _MOONEP_MODULE, _MOONEP_IMPORT_ERROR
    if _MOONEP_MODULE is not None or _MOONEP_IMPORT_ERROR is not None:
        return _MOONEP_MODULE
    try:
        import moonep_ascend  # type: ignore[import-not-found]

        _MOONEP_MODULE = moonep_ascend
    except BaseException as exc:  # noqa: BLE001 - report the real import error later
        _MOONEP_IMPORT_ERROR = exc
    return _MOONEP_MODULE


def moonep_available() -> bool:
    return _import_moonep() is not None


def require_moonep() -> Any:
    module = _import_moonep()
    if module is None:
        raise RuntimeError(
            "MoonEP backend requires the `moonep_ascend` package "
            "(MoonEP-Ascend-Infer) to be installed. "
            f"Import error: {_MOONEP_IMPORT_ERROR!r}"
        )
    return module


def _apply_env(cfg) -> None:
    """Push MoonEP kernel knobs into the environment before Buffer creation.

    The Ascend kernels read ``MOONEP_*_AIV`` once at workspace creation, so
    this must run before the first Buffer of the process.
    """
    env = {
        "MOONEP_DISPATCH_AIV": cfg.dispatch_aiv,
        "MOONEP_PREFETCH_AIV": cfg.prefetch_aiv,
        "MOONEP_COMBINE_AIV": cfg.combine_aiv,
        "MOONEP_PLANNING_AIV": cfg.planning_aiv,
    }
    for key, value in env.items():
        os.environ.setdefault(key, str(value))


def _import_moonep_ops() -> Any | None:
    """Import the low-level ``moonep_ops`` extension (optional)."""
    try:
        import moonep_ops  # type: ignore[import-not-found]

        return moonep_ops
    except BaseException:  # noqa: BLE001 - optional; full-view API degrades
        return None


class MoonEPLayerState:
    """Per-layer MoonEP state: one Buffer, weight home views, planner glue."""

    def __init__(self, runtime: "MoonEPRuntime", capacity: int, layer_index: int = -1):
        self.runtime = runtime
        self.capacity = capacity
        # One Buffer per process: aclshmem allows a single shmem session, so
        # every layer points at the same heap. In inference mode each layer owns
        # a slice of the shared out-of-heap home window (``home_layers``);
        # otherwise the heap carries a single home segment that layers take
        # turns uploading into.
        self.buffer = runtime.shared_buffer()
        self.layer_index = layer_index
        # ★ 2026-12-17 W8A8: 本层权重/数据面 dtype (bf16 / w8a8) — 由 runtime
        #   layer_dtypes 表解析; 与 _layers 插入序 (= 模型 MoE 层顺序) 对齐。
        self.quant_kind = (
            runtime.layer_dtypes[layer_index]
            if runtime.inference_mode and 0 <= layer_index < len(runtime.layer_dtypes)
            else "bf16"
        )
        self._uploaded = False
        # Weight views are resolved lazily: create_workspace happens inside the
        # Buffer's first dispatch/combine, not in its constructor.
        self._weight_full_views: list[torch.Tensor | None] | None = None
        self._proj_views: dict[tuple[int, int], torch.Tensor] = {}
        self._scale_views: dict[tuple[int, int], torch.Tensor] = {}
        # ``prefetch_overlap``: the plan's prefetch was already launched
        # on the prefetch stream from inside ``buffer.dispatch`` (see
        # ``MoonEPLayerState.dispatch``); ``prefetch()`` consumes this plan
        # identity and returns None so the caller skips its own wait.
        self._prefetched_plan = None

    # ── weights ─────────────────────────────────────────────────────
    def weight_2proj_view(self, projection: int, slot: int = 2) -> torch.Tensor:
        """Inference weight view, byte-identical to the vLLM parameter.

        ``projection=0`` -> ``w13`` ``[rows, 2Hp, H]`` in the parameter's native
        ``[N, K]`` order (gate in the first ``Hp`` rows, up in the last);
        ``projection=1`` -> ``w2`` ``[rows, H, Hp]``. The forward transposes to
        ``[K, N]`` only as a strided view at the grouped GEMM. ``slot=2`` spans the home
        rows ``[0, epn)`` and the prefetch slots ``[epn, epn+B)`` as one
        contiguous block, so each projection is a single grouped GEMM.

        The home slice is the parameter's home: :meth:`_land_into_home` copies
        the shard in once at load time and the forward only switches ``layer``.
        """
        rt = self.runtime
        if not rt.inference_mode:
            raise RuntimeError(
                "2-projection weight views require MoonEP inference mode "
                "(set moonep.num_layers > 0)"
            )
        key = (projection, slot)
        view = self._proj_views.get(key)
        if view is None:
            view = self.buffer.weight_2proj_view(projection, slot, self._heap_layer(rt))
            self._proj_views[key] = view
        return view

    def weight_scale_view(self, projection: int, slot: int = 2) -> torch.Tensor:
        """★ 2026-12-17 W8A8: 本层权重 scale 视图 [rows, N] bf16 (per-output-channel).

        projection 0: N = 2Hp; 1: N = H。slot 0 = home 行 / 2 = 整段 (home +
        prefetch 槽)。仅 w8a8 层存在; bf16 层调用报错。
        """
        rt = self.runtime
        if self.quant_kind != "w8a8":
            raise RuntimeError(
                f"weight_scale_view requires a w8a8 layer, layer {self.layer_index} is {self.quant_kind}"
            )
        key = (projection, slot)
        view = self._scale_views.get(key)
        if view is None:
            view = self.buffer.weight_scale_view(projection, slot, self._heap_layer(rt))
            self._scale_views[key] = view
        return view

    def weight_full_view(self, group: int) -> torch.Tensor:
        """Legacy 3-group view ``[epn+B, K, N]`` (training layout only).

        The std heap in ``num_layers=0`` mode stores gate/up/down as three
        equal-shaped blocks: gate/up rows ``[H, Hp]`` and down rows ``[Hp, H]``,
        both contiguous. Contiguity matters — a transposed view over the
        ``from_blob`` heap is rejected by ``npu_grouped_matmul`` ("symbolic
        tensor" error).
        """
        if self.runtime.inference_mode:
            raise RuntimeError(
                "3-group weight views do not exist in inference mode; "
                "use weight_2proj_view(0/1)"
            )
        if self._weight_full_views is None:
            self._weight_full_views = [self._make_full_view(g) for g in range(3)]
        return self._weight_full_views[group]

    def _make_full_view(self, group: int) -> torch.Tensor:
        ops = self.runtime.ops
        if ops is None or not hasattr(ops, "get_std_weight_full_view"):
            raise RuntimeError(
                "The installed moonep_ops build has no `get_std_weight_full_view`. "
                "MoonEP grouped GEMM needs one contiguous [epn+B, Hp, H] view "
                "covering home and prefetch-slot rows; rebuild MoonEP-Ascend-Infer "
                "with the full-view op (see ops/prefetch/op_host/moonep_prefetch_host.cpp)."
            )
        rt = self.runtime
        # Resolving the home view first forces _ensure_workspace().
        self._home_rows_view(group)
        full = ops.get_std_weight_full_view(
            self.buffer._ws, group, self._heap_layer(rt)
        )  # [epn+B, H, Hp]
        # gate/up are stored [H, Hp] = [K, N]; down is [Hp, H] = [K, N].
        return full if group < 2 else full.view(rt.epn + rt.B, rt.Hp, rt.H)

    def upload_weights(self, layer: torch.nn.Module) -> None:
        """Make this layer's expert shard resident in its weight home.

        Inference mode: the shard is landed once at load time
        (``moonep_land_weights``); this is a no-op after that, and a lazy
        fallback if the load hook never ran.

        ``num_layers=0`` (training layout): one shared in-heap home, re-uploaded
        on every layer switch.
        """
        rt = self.runtime
        if rt.inference_mode:
            if self._uploaded:
                return
            self._land_into_home(layer)
            return
        if rt.weight_owner == id(layer):
            return
        epn = rt.epn
        lo, hi = rt.ep_rank * epn, (rt.ep_rank + 1) * epn

        w13 = getattr(layer, "w13_weight", None)
        if w13 is None:
            w13 = getattr(layer, "w13_weight_list", None)
        w2 = getattr(layer, "w2_weight", None)
        if w2 is None:
            w2 = getattr(layer, "w2_weight_list", None)
        if w13 is None or w2 is None:
            raise RuntimeError(
                "MoonEP requires layer.w13_weight and layer.w2_weight; "
                f"got w13={type(w13)}, w2={type(w2)}"
            )
        if isinstance(w13, (list, tuple)) or isinstance(w2, (list, tuple)):
            raise NotImplementedError("MoonEP does not support per-expert weight lists (dynamic EPLB layout) yet.")

        H, Hp = rt.H, rt.Hp
        # vllm-ascend's AscendRoutedExperts holds only this EP rank's shard:
        # w13_weight is [epn, H, 2Hp] and w2_weight [epn, Hp, H]. Some paths
        # keep the full [E, ...] table instead; accept both and select the
        # local rows either way.
        if tuple(w13.shape) == (rt.E, H, 2 * Hp) and tuple(w2.shape) == (rt.E, Hp, H):
            w13, w2 = w13[lo:hi], w2[lo:hi]
        elif tuple(w13.shape) != (epn, H, 2 * Hp) or tuple(w2.shape) != (epn, Hp, H):
            raise RuntimeError(
                "MoonEP expects w13_weight to be either "
                f"[{epn}, {H}, {2 * Hp}] (EP-local shard) or [{rt.E}, {H}, {2 * Hp}] (full table), "
                f"and w2_weight [{epn}, {Hp}, {H}] or [{rt.E}, {Hp}, {H}] ([K, N] layout); "
                f"got w13={tuple(w13.shape)}, w2={tuple(w2.shape)}"
            )

        gate = w13[:, :, :Hp]  # [epn, H, Hp] ([K, N])
        up = w13[:, :, Hp:]  # [epn, H, Hp]
        down = w2  # [epn, Hp, H]

        for group, src in enumerate((gate, up, down)):
            self._home_rows_view(group).copy_(src)

        rt.weight_owner = id(layer)
        self._uploaded = True
        if rt.release_source_weights:
            self._release_source_weights(layer)
        logger.info(
            "MoonEP layer weights uploaded (rank %d, layer %d, experts %d..%d, H=%d, Hp=%d)",
            rt.ep_rank,
            self.layer_index,
            lo,
            hi - 1,
            H,
            Hp,
        )

    def _land_into_home(self, layer: torch.nn.Module) -> None:
        """Copy this layer's shard into its home slice, then drop the source.

        The home rows are stored in the parameter's native ``[N, K]`` order and
        the same per-expert shapes as ``layer.w13_weight`` / ``w2_weight`` (see
        ``process_weights_after_loading``), so landing is one straight
        device-to-device copy per projection — no transpose, no format cast, no
        second resident copy once the source is released.
        """
        rt = self.runtime
        if self._uploaded:
            return
        epn, H, Hp = rt.epn, rt.H, rt.Hp
        lo, hi = rt.ep_rank * epn, (rt.ep_rank + 1) * epn

        if self.quant_kind == "w8a8":
            w13 = getattr(layer, "w13_weight", None)
            w2 = getattr(layer, "w2_weight", None)
            if w13 is None or w2 is None:
                raise RuntimeError(
                    "MoonEP requires layer.w13_weight and layer.w2_weight; "
                    f"got w13={type(w13)}, w2={type(w2)}"
                )
            if isinstance(w13, (list, tuple)) or isinstance(w2, (list, tuple)):
                raise NotImplementedError(
                    "MoonEP does not support per-expert weight lists (dynamic EPLB layout) yet.")
            if tuple(w13.shape) == (rt.E, 2 * Hp, H) and tuple(w2.shape) == (rt.E, H, Hp):
                w13, w2 = w13[lo:hi], w2[lo:hi]
            if tuple(w13.shape) != (epn, 2 * Hp, H) or tuple(w2.shape) != (epn, H, Hp):
                raise RuntimeError(
                    "MoonEP W8A8 inference landing expects the parameters in their native "
                    f"[N, K] layout: w13 [{epn}, {2 * Hp}, {H}] int8 (or [{rt.E}, ...]) and "
                    f"w2 [{epn}, {H}, {Hp}] int8; got w13={tuple(w13.shape)} ({w13.dtype}), "
                    f"w2={tuple(w2.shape)} ({w2.dtype}). If the ascend transpose / NZ cast "
                    "in process_weights_after_loading already ran, MoonEP's landing hook is out of order."
                )
            self.weight_2proj_view(0, 0).copy_(w13)
            self.weight_2proj_view(1, 0).copy_(w2)
            for sname, proj in (("w13_weight_scale", 0), ("w2_weight_scale", 1)):
                src = getattr(layer, sname, None)
                if src is None:
                    continue
                if tuple(src.shape)[0] == rt.E:
                    src = src[lo:hi]
                nper = (2 * Hp) if proj == 0 else H
                if int(src.numel()) == epn * nper:
                    self.weight_scale_view(proj, 0).copy_(src.reshape(epn, nper))
                else:
                    raise RuntimeError(
                        f"MoonEP W8A8 scale param {sname} shape {tuple(src.shape)} does not "
                        f"match epn={epn} x {nper}"
                    )
            self._uploaded = True
            rt.weight_owner = id(layer)
            if rt.release_source_weights:
                self._release_source_weights(layer)
            logger.info(
                "MoonEP layer W8A8 weights landed (rank %d, layer %d, experts %d..%d, H=%d, Hp=%d)",
                rt.ep_rank, self.layer_index, lo, hi - 1, H, Hp,
            )
            return

        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        if w13 is None or w2 is None:
            raise RuntimeError(
                "MoonEP requires layer.w13_weight and layer.w2_weight; "
                f"got w13={type(w13)}, w2={type(w2)}"
            )
        if isinstance(w13, (list, tuple)) or isinstance(w2, (list, tuple)):
            raise NotImplementedError(
                "MoonEP does not support per-expert weight lists (dynamic EPLB layout) yet."
            )
        if tuple(w13.shape) == (rt.E, 2 * Hp, H) and tuple(w2.shape) == (rt.E, H, Hp):
            w13, w2 = w13[lo:hi], w2[lo:hi]
        if tuple(w13.shape) != (epn, 2 * Hp, H) or tuple(w2.shape) != (epn, H, Hp):
            raise RuntimeError(
                "MoonEP inference landing expects the parameters in their native "
                f"[N, K] layout: w13 [{epn}, {2 * Hp}, {H}] (or [{rt.E}, ...]) and "
                f"w2 [{epn}, {H}, {Hp}] (or [{rt.E}, ...]); got "
                f"w13={tuple(w13.shape)}, w2={tuple(w2.shape)}. If the ascend "
                "transpose in process_weights_after_loading already ran, the "
                "parameters are [K, N] and MoonEP's landing hook is out of order."
            )

        self.weight_2proj_view(0, 0).copy_(w13)
        self.weight_2proj_view(1, 0).copy_(w2)
        self._uploaded = True
        rt.weight_owner = id(layer)
        if rt.release_source_weights:
            self._release_source_weights(layer)
        logger.info(
            "MoonEP layer weights landed in home (rank %d, layer %d, experts %d..%d, H=%d, Hp=%d)",
            rt.ep_rank,
            self.layer_index,
            lo,
            hi - 1,
            H,
            Hp,
        )

    def bind_parameter_views(self, layer: torch.nn.Module) -> bool:
        """Point the layer's expert parameters at the home slice (no copy).

        bf16 layers: w13_weight / w2_weight only.
        w8a8 layers: w13_weight / w2_weight (int8) + w13_weight_scale /
        w2_weight_scale (bf16, bound to the scale-arena home rows).  weight_offset
        is unused by MoonEP's grouped GEMM and is released at post-load.

        ``param.data = home_view`` keeps the ``Parameter`` object (and its
        ``weight_loader`` attribute) while its storage becomes the home rows, so
        the weight loader writes straight into the home window. Returns False
        when the parameter shape/dtype is not the per-rank native shard (a full
        ``[E, ...]`` table cannot be bound); the caller then falls back to the
        post-load landing copy.
        """
        rt = self.runtime
        if not rt.inference_mode:
            return False
        if self.quant_kind == "w8a8":
            specs = (
                ("w13_weight", 0, "weight"),
                ("w2_weight", 1, "weight"),
                ("w13_weight_scale", 0, "scale"),
                ("w2_weight_scale", 1, "scale"),
            )
        else:
            specs = (
                ("w13_weight", 0, "weight"),
                ("w2_weight", 1, "weight"),
            )
        targets = []
        for name, proj, kind in specs:
            param = getattr(layer, name, None)
            if param is None:
                continue
            if kind == "weight":
                view = self.weight_2proj_view(proj, 0)
            else:
                view = self.weight_scale_view(proj, 0)
                if tuple(view.shape) != tuple(param.shape) and int(view.numel()) == int(param.numel()):
                    view = view.view(*param.shape)
            if tuple(param.shape) != tuple(view.shape) or param.dtype != view.dtype:
                logger.warning(
                    "MoonEP cannot bind %s (shape %s, dtype %s) to its home/scale "
                    "view (shape %s, dtype %s) on %s layer %d",
                    name,
                    tuple(param.shape),
                    param.dtype,
                    tuple(view.shape),
                    view.dtype,
                    self.quant_kind,
                    self.layer_index,
                )
                targets = []
                break
            targets.append((param, view))
        bound = bool(targets)
        if bound:
            with torch.no_grad():
                for param, view in targets:
                    param.data = view
            self._uploaded = True
            rt.weight_owner = id(layer)
            logger.info(
                "MoonEP layer weights bound to home (rank %d, layer %d, kind %s, "
                "experts %d..%d, H=%d, Hp=%d)",
                rt.ep_rank,
                self.layer_index,
                self.quant_kind,
                rt.ep_rank * rt.epn,
                (rt.ep_rank + 1) * rt.epn - 1,
                rt.H,
                rt.Hp,
            )
        else:
            logger.warning(
                "MoonEP could not bind layer %d (%s) weights to home; falling back "
                "to a post-load landing copy, which roughly doubles the expert-weight "
                "footprint",
                self.layer_index,
                self.quant_kind,
            )
        return bound

    def land_weights(self, layer: torch.nn.Module) -> None:
        """Public load-time landing hook (see :meth:`_land_into_home`)."""
        if self.runtime.inference_mode:
            self._land_into_home(layer)

    def _release_source_weights(self, layer: torch.nn.Module) -> None:
        """Drop the original expert parameters once they live in the home slice.

        Only valid in inference mode: MoonEP's expert MLP reads the heap views,
        so the plain ``w13_weight``/``w2_weight`` parameters have no consumer
        after the upload. Removing them from the module's parameter registry
        (rather than assigning None, which ``nn.Module`` rejects for a
        registered parameter) is what lets the caching allocator reclaim them.
        """
        rt = self.runtime
        if not rt.inference_mode:
            return
        names = ("w13_weight", "w2_weight")
        if self.quant_kind == "w8a8":
            # ★ 2026-12-17 W8A8: scale 已绑/已落 home 后源参数不再需要;
            #   weight_offset 在 MoonEP GEMM 中不使用, 一并释放。
            names = names + (
                "w13_weight_scale",
                "w2_weight_scale",
                "w13_weight_offset",
                "w2_weight_offset",
            )
        for name in names:
            param = getattr(layer, name, None)
            if param is None:
                continue
            params = getattr(layer, "_parameters", None)
            if params is not None and name in params:
                del params[name]
            try:
                object.__setattr__(layer, name, None)
            except BaseException:  # noqa: BLE001 - best effort, never fatal
                pass
        torch.npu.empty_cache()

    def _heap_layer(self, rt: "MoonEPRuntime") -> int:
        """Layer index for weight views (``-1`` = legacy in-heap home)."""
        return self.layer_index if rt.inference_mode else -1

    def _home_rows_view(self, group: int) -> torch.Tensor:
        """``[epn, K, N]`` view over the home rows of one projection."""
        rt = self.runtime
        home = self.buffer.weight_home_view(group, self._heap_layer(rt))  # [epn, H, Hp]
        return home if group < 2 else home.view(rt.epn, rt.Hp, rt.H)

    # ── communication ───────────────────────────────────────────────
    def dispatch(
        self,
        hidden_sh: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        async_finish: bool = True,
        prefetch_hook=None,
        act_scale: torch.Tensor | None = None,
    ):
        """Dispatch this rank's tokens.

        ``tokens_per_expert`` is an argument rather than a ``bincount`` here:
        bincount needs a host round-trip on NPU and therefore cannot live
        inside a captured acl graph. The caller derives it with a fixed-length
        device scatter-add instead.

        ``async_finish`` defaults to True so the buffer skips its
        ``aclrtSynchronizeStream``; the returned event is a device-side
        dependency the caller waits on (``event.wait()``), which is graph-safe.

        ``prefetch_hook``: forwarded to ``buffer.dispatch`` while a plan exists
        and the dispatch kernel has not been launched. ``inference_mode`` wires
        it to :meth:`prefetch` when ``prefetch_overlap`` is on (config default).
        """
        rt = self.runtime
        hook = prefetch_hook
        if hook is None and async_finish and rt.inference_mode and rt.prefetch_overlap:
            # ``prefetch_overlap``: launch this layer's prefetch from the
            # plan-ready / dispatch-not-yet-launched window that ``buffer.dispatch``
            # exposes, on the dedicated prefetch stream. Write regions are disjoint
            # (prefetch writes the [epn, epn+B) slot rows; dispatch writes the
            # hidden / weights / status segments), and ``buffer.dispatch`` folds
            # the returned event into its done event via ``wait_events``, so the
            # caller's ``done.wait()`` still covers both kernels.
            pf_stream = self.buffer.prefetch_stream

            def hook(plan):
                done = self.buffer.prefetch_weight(
                    plan,
                    async_finish=True,
                    layer=self.layer_index if rt.inference_mode else 0,
                    stream=pf_stream,
                )
                self._prefetched_plan = plan
                return done

        result = self.buffer.dispatch(
            hidden_sh,
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            tokens_per_expert,
            async_finish=async_finish,
            prefetch_hook=hook,
            act_scale=act_scale,
        )
        # ★ 2026-12-17 W8A8: 统一返 6-tuple (..., done, scale_out);
        #   bf16 数据面 / 训练布局 scale_out = None。
        if act_scale is not None:
            if async_finish:
                hidden_nvsh, route_weights_nvs, cu_seqlens, plan, scale_out, done = result
                return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, done, scale_out
            hidden_nvsh, route_weights_nvs, cu_seqlens, plan, scale_out = result
            return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, None, scale_out
        if async_finish:
            hidden_nvsh, route_weights_nvs, cu_seqlens, plan, done = result
            return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, done, None
        hidden_nvsh, route_weights_nvs, cu_seqlens, plan = result
        return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, None, None

    def prefetch(self, plan, async_finish: bool = True, stream=None):
        rt = self.runtime
        # ``prefetch_overlap``: ``dispatch`` already launched this plan's
        # prefetch on the prefetch stream and folded it into its done event.
        # Consume the marker and report "nothing to wait for" — the layer code's
        # ``prefetch_done.wait()`` then becomes a no-op. There is no duplicate
        # transfer: ``buffer.prefetch_weight`` is not called a second time.
        if self._prefetched_plan is plan:
            self._prefetched_plan = None
            return None
        layer = self.layer_index if rt.inference_mode else 0
        return self.buffer.prefetch_weight(
            plan, async_finish=async_finish, layer=layer, stream=stream)

    def combine(self, plan, hidden_nvsh: torch.Tensor, num_tokens: int,
                async_finish: bool = True, s_run: int = 0,
        hidden_scale: torch.Tensor | None = None):
        """K-sum the expert outputs back to ``[s_run, H]`` then cut to ``num_tokens``."""
        s_run = int(s_run) if s_run else int(hidden_nvsh.shape[0]) // self.runtime.K
        if async_finish:
            out, _, _, done = self.buffer.combine(
                plan=plan, hidden_nvsh=hidden_nvsh, async_finish=True, s_run=s_run,
                hidden_scale=hidden_scale,
            )
            return out[:num_tokens], done
        out, _, _ = self.buffer.combine(
            plan=plan, hidden_nvsh=hidden_nvsh, s_run=s_run, hidden_scale=hidden_scale
        )
        return out[:num_tokens], None

    def slot_route_weights(self, plan, route_weights_nvs: torch.Tensor, n_rows: int,
                           s_run: int | None = None) -> torch.Tensor:
        """Turn token-major ``[S*K]`` route weights into this rank's slot order.

        ``dispatch`` returns the weights in the caller's token order (row
        ``t*K + k``) while ``hidden_nvsh`` follows this rank's segment of the
        global packed slot space ``[0, R*NvS)``. ``plan.dst`` is the packed
        destination table (``dest*NvS + offset``), and a slot usually holds
        another rank's token, so each rank scatters the weights it owns and the
        EP group sums. Every global slot is written by exactly one rank, so the
        sum is exact — this is the same assembly the training-side backward
        uses.

        ``dst`` carries the duplicate-slot encoding: rows whose top-k copy lands
        in the *same* slot as another copy of the same token are stored as
        ``-dst - 1`` (see ``planning._dedup_dst``). Those rows share one
        dispatched row, so their weights must be **added** into that slot
        (``out * (w_a + w_b)`` is what the two copies would have contributed).
        Scattering with ``scatter_add_`` gives that for free; using the signed
        value directly (or ``index_copy_``) drops the duplicates into bogus
        slots.

        Returns ``[n_rows]`` fp32; slots with no owner (padding tail) stay 0.
        """
        rt = self.runtime
        # ★ 分离后只处理本次运行的 slot 空间 [0, R*nvs_run):
        #   nvs_run = s_run*K; 默认由快照行数 (n_rows = nvS_run) 推出。
        s_run = int(s_run) if s_run else n_rows // rt.K
        nvs = s_run * rt.K
        dev = route_weights_nvs.device
        flat = route_weights_nvs.reshape(-1)[:nvs].to(torch.float32)
        dst = plan.dst.reshape(-1).to(torch.int64)
        raw = torch.where(dst < 0, -dst - 1, dst)
        full = torch.zeros(rt.R * nvs, dtype=torch.float32, device=dev)
        valid = min(flat.numel(), raw.numel())
        full.scatter_add_(0, raw[:valid], flat[:valid])
        if rt.R > 1:
            torch.distributed.all_reduce(full, group=rt.device_group)
        lo = rt.ep_rank * nvs
        # 推理时 ``token_dispatch`` 已把 token 按 rank 轮转切片, 各 rank 的
        # token 互不重叠, 每个全局槽恰好由一个 rank 写入 —— 与训练布局一致,
        # 求和即精确值, 不需要再平均。
        return full[lo : lo + n_rows]

    # ── planning helpers ────────────────────────────────────────────
    def local_counts(self, cu_seqlens: torch.Tensor, s_run: int | None = None) -> torch.Tensor:
        """Fold the global ``cu_seqlens[E+B]`` into this rank's ``[epn+B]`` counts.

        Rows ``[rank*epn, (rank+1)*epn)`` are the home experts and
        ``[E, E+B)`` the prefetch slots. Other experts' segments are empty on
        this rank, so dropping them preserves the dispatched row order.

        The dispatched buffer has ``s_run * K`` rows for this step (capacity
        stays the heap size; the kernel only fills the running slots); rows
        past the last valid segment are padding (zero activations, zero route
        weight). They are folded into the final slot so grouped GEMM emits the
        full ``[s_run * K, H]`` buffer that ``combine`` expects — otherwise its
        output would stop at the last real token.

        The result is int64: ``npu_grouped_matmul`` rejects int32 ``group_list``
        (aclnnGroupedMatmulV5 parameter error).
        """
        rt = self.runtime
        seg = torch.diff(cu_seqlens, prepend=cu_seqlens.new_zeros(1))
        lo, hi = rt.ep_rank * rt.epn, (rt.ep_rank + 1) * rt.epn
        counts = torch.cat([seg[lo:hi], seg[rt.E : rt.E + rt.B]]).to(torch.int64)
        # ★ 只补齐运行 S 的 slot 数 (容量只决定堆大小, 不再放大 GMM 计算量)。
        s_run = int(s_run) if s_run else rt.capacity
        counts[-1] += s_run * rt.K - counts.sum()
        return counts


class MoonEPRuntime:
    """Process-wide MoonEP state (one instance per process)."""

    _instance: "MoonEPRuntime | None" = None

    @staticmethod
    def _resolve_layer_dtypes(cfg, num_layers: int) -> list[str]:
        """Resolve per-MoE-layer weight dtype list ("bf16" | "w8a8").

        Priority: explicit ``moonep.layer_dtypes`` (list from additional_config)
        > derived from the model's backbone MoE layer plan + ModelSlim
        ``quant_description`` > all-bf16 when no VllmConfig is available.
        MoonEP supports only W8A8_DYNAMIC for quantized MoE layers; other
        quant types raise NotImplementedError.
        """
        explicit = getattr(cfg, "layer_dtypes", None)
        if explicit is not None:
            dtypes = [str(d) for d in explicit]
            if len(dtypes) != num_layers:
                raise ValueError(
                    f"moonep.layer_dtypes len {len(dtypes)} != num_layers {num_layers}")
            return dtypes

        try:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        except BaseException:
            vllm_config = None
        if vllm_config is None:
            return ["bf16"] * num_layers
        return resolve_moonep_layer_dtypes(vllm_config, num_layers)

    @classmethod
    def get(cls, moe_config) -> "MoonEPRuntime":
        if cls._instance is None:
            cls._instance = cls(moe_config)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the singleton (tests / engine teardown)."""
        if cls._instance is not None:
            # Layers share one Buffer; destroy it exactly once.
            cls._instance._layers.clear()
            cls._instance._scratch.clear()
            if cls._instance._buffer is not None:
                cls._instance._buffer.destroy()
        cls._instance = None

    def __init__(self, moe_config):
        cfg = get_ascend_config().moonep
        moonep = require_moonep()
        self.ops = _import_moonep_ops()
        self.cfg = cfg

        self.ep_group = get_ep_group()
        self.device_group = self.ep_group.device_group
        self.R = self.ep_group.world_size
        self.E = int(moe_config.num_experts)
        if self.E % self.R != 0:
            raise ValueError(f"MoonEP requires num_experts({self.E}) divisible by ep_size({self.R})")
        self.epn = self.E // self.R
        self.ep_rank = self.ep_group.rank_in_group

        self.H = int(moe_config.hidden_dim)
        self.Hp = int(moe_config.intermediate_size_per_partition)
        self.K = int(moe_config.experts_per_token)
        self.B = int(cfg.num_prefetch_slots)
        # ── overlap switches (both default ON, config field is authoritative) ──
        # ``prefetch_overlap``: run the per-layer weight prefetch on the dedicated
        # prefetch stream in the plan-ready / dispatch-not-yet-launched window,
        # so it overlaps the dispatch kernel. ``slot_rw_overlap``: defer
        # ``dispatch_done.wait()`` past ``local_counts``/``slot_route_weights``
        # (neither reads dispatch output) so their scatter + EP all-reduce
        # overlap the dispatch too. Set the config field to false to restore the
        # original serial schedule. There is no environment-variable override:
        # vLLM rebuilds the worker environment, so ``MOONEP_*`` exported before
        # ``vllm serve`` never reaches this runtime. See the comments at each
        # call site.
        self.prefetch_overlap = bool(getattr(cfg, "prefetch_overlap", True))
        self.slot_rw_overlap = bool(getattr(cfg, "slot_rw_overlap", True))
        logger.info(
            "MoonEP overlap flags (rank %d): prefetch_overlap=%s slot_rw_overlap=%s",
            self.ep_rank, self.prefetch_overlap, self.slot_rw_overlap,
        )

        # Inference layout: one home slice per MoE layer, no fp32 grad heap.
        # ``num_layers=None`` auto-derives the backbone MoE layer count from the
        # model config; ``num_layers=0`` keeps the training layout (single shared
        # home, per-layer re-upload) — required when EPLB mutates expert placement.
        raw_num_layers = getattr(cfg, "num_layers", None)
        if raw_num_layers is None:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is None:
                raise ValueError(
                    "moonep.num_layers is None (auto) but no VllmConfig is available to "
                    "derive the model's MoE layer count; set "
                    "additional_config.moonep.num_layers explicitly."
                )
            num_layers = resolve_moonep_num_layers(vllm_config)
        else:
            num_layers = int(raw_num_layers)
        self.num_layers = num_layers
        self.inference_mode = self.num_layers > 0
        # 方案 A: slot 环形复用深度 P (只在推理 home 窗口布局下生效)。
        self.prefetch_layers = int(getattr(cfg, "prefetch_layers", 2)) if self.inference_mode else 0
        logger.info("MoonEP slot ring (rank %d): prefetch_layers=%d (layers=%d)",
                    self.ep_rank, self.prefetch_layers, self.num_layers)

        # Single bucket for now: only ``buckets[-1]`` sizes the heap (a bucket
        # pool is blocked by aclshmem's single-session rule). ``bucket`` is the
        # **per-rank** token capacity: vLLM-ascend already splits a batch across
        # the TP group before the MoE layer, so it does not divide by R here.
        # ``None`` means auto — resolved once in the platform config, this is a
        # lazy fallback for direct callers (tests, non-platform entry points).
        buckets = cfg.buckets
        if buckets is None:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is None:
                raise ValueError(
                    "moonep.buckets is None (auto) but no VllmConfig is available to "
                    "derive it; set additional_config.moonep.buckets explicitly."
                )
            buckets = resolve_moonep_buckets(
                None,
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.parallel_config.tensor_parallel_size,
            )
        self.capacity = int(buckets[-1])
        self.release_source_weights = bool(
            getattr(cfg, "release_source_weights", False)
        ) and self.inference_mode

        # ★ 2026-12-17 W8A8: 每层权重 dtype 表 (bf16/w8a8) + 数据面开关
        self.act_int8 = bool(getattr(cfg, "act_int8", True))
        self.combine_int8 = bool(getattr(cfg, "combine_int8", True))
        if self.inference_mode:
            self.layer_dtypes = self._resolve_layer_dtypes(cfg, self.num_layers)
            logger.info(
                "MoonEP layer dtypes (rank %d, %d layers): %s  act_int8=%s combine_int8=%s",
                self.ep_rank, self.num_layers,
                "".join("W" if d == "w8a8" else "B" for d in self.layer_dtypes),
                self.act_int8, self.combine_int8,
            )
        else:
            self.layer_dtypes = ["bf16"] * self.num_layers

        # ── cross-layer scratch (inference only) ───────────────────────
        # MoE layers run one after another, so a single capacity-sized block per
        # (trailing shape, dtype) serves everyone; callers slice it to the
        # running row count. Pooling matters because the allocator runs with
        # ``expandable_segments:True`` (vllm-ascend default): a per-layer fresh
        # allocation empties its segment on release and the next layer maps it
        # again (aclrtMallocPhysical/FreePhysical + UnmapMem), ~2.3 s per 64K
        # prefill step. Reusing the block keeps the segment non-empty, while
        # allocating at full capacity prevents the cache from growing with every
        # distinct batch token count (which previously accumulated until OOM).
        # ``MOONEP_SCRATCH_POOL=0`` disables it for A/B runs.
        self._scratch_on = self.inference_mode and os.environ.get(
            "MOONEP_SCRATCH_POOL", "1") == "1"
        self._scratch: dict[tuple, torch.Tensor] = {}

        _apply_env(cfg)
        self._layers: dict[int, MoonEPLayerState] = {}
        self._buffer = None
        # ``id()`` of the layer whose expert shard currently sits in the heap;
        # None until the first upload. Links are kept alive by ``_layers``.
        self.weight_owner: int | None = None

        # ── optional remote-stats max (sizing ``num_prefetch_slots``) ──
        # ``MOONEP_REMOTE_STATS=1`` makes the planner attach ``remote_stats_max``
        # (device amax of the [R, 2] table: per-destination remote expert count,
        # home prefetch count). We fold it into a device accumulator here —
        # no host read per layer — and ``MOONEP_REMOTE_STATS_LOG=N`` prints it
        # (one sync) every N plans. Both off by default: the main path allocates
        # nothing and the planner computes nothing extra.
        self._rs_stats_on = os.environ.get("MOONEP_REMOTE_STATS", "0").strip().lower() \
            not in ("", "0", "false", "off", "no")
        self._rs_acc: torch.Tensor | None = None
        self._rs_plans = 0
        try:
            self._rs_log_every = int(os.environ.get("MOONEP_REMOTE_STATS_LOG", "0"))
        except ValueError:
            self._rs_log_every = 0

    def track_remote_stats(self, plan) -> None:
        """Fold ``plan.remote_stats_max`` into a device accumulator (no D2H).

        Active only with ``MOONEP_REMOTE_STATS=1``; a no-op otherwise. Column 0
        is the per-destination remote expert count — the quantity that must stay
        ``<= num_prefetch_slots`` or the planner silently folds the overflow
        into the last slot — and column 1 is the home-prefetch count. The
        accumulator holds the max over the window, so a decode/prefill run shows
        the worst routing skew it actually hit.

        ``MOONEP_REMOTE_STATS_LOG=N`` prints and resets it every N plans. The
        print is skipped while a graph is being captured (the host read would
        abort the capture); with ``cudagraph_mode=FULL_DECODE_ONLY`` this still
        covers eager prefill, which is where the skew peaks. Replayed decode
        steps keep accumulating on device without logging.
        """
        if not self._rs_stats_on:
            return
        m = getattr(plan, "remote_stats_max", None)
        if m is None:
            return
        if self._rs_acc is None:
            self._rs_acc = torch.zeros(2, dtype=torch.int32, device=m.device)
        torch.maximum(self._rs_acc, m, out=self._rs_acc)
        self._rs_plans += 1
        n = self._rs_log_every
        if n <= 0 or self._rs_plans % n != 0:
            return
        npu = getattr(torch, "npu", None)
        fn = getattr(npu, "is_current_stream_capturing", None)
        if fn is not None:
            try:
                if bool(fn()):
                    return
            except Exception:  # noqa: BLE001 - backend without capture support
                pass
        vals = self._rs_acc.tolist()
        logger.info(
            "MoonEP remote_stats max (rank %d, last %d plans): remote_experts_per_dest=%d, "
            "home_prefetch=%d, num_prefetch_slots B=%d%s",
            self.ep_rank, n, vals[0], vals[1], self.B,
            " — MAX > B, routing skew exceeds the prefetch slots" if vals[0] > self.B else "",
        )
        self._rs_acc.zero_()

    def scratch(self, shape, dtype, capacity_rows: int | None = None) -> torch.Tensor | None:
        """Reusable capacity-sized activation block sliced to ``shape[0]`` rows.

        One backing tensor is allocated per ``(trailing shape, dtype,
        capacity_rows)`` at full capacity and reused across MoE layers; the
        returned view is contiguous and has exactly ``shape``. ``capacity_rows``
        defaults to the MoE slot capacity ``capacity * K``. ``None`` means
        pooling is disabled and the caller must allocate.
        """
        if not self._scratch_on:
            return None
        rows = int(shape[0])
        tail = tuple(shape[1:])
        cap = self.capacity * self.K if capacity_rows is None else int(capacity_rows)
        if rows > cap:
            raise ValueError(
                f"MoonEP scratch rows {rows} exceed capacity rows {cap} "
                f"(shape={tuple(shape)}, dtype={dtype})"
            )
        key = (tail, dtype, cap)
        t = self._scratch.get(key)
        if t is None:
            t = torch.empty((cap, *tail), dtype=dtype, device=f"npu:{torch.npu.current_device()}")
            self._scratch[key] = t
        return t[:rows]

    def shared_buffer(self):
        """The process-wide Buffer, created on first touch."""
        if self._buffer is None:
            self._buffer = self._create_buffer(self.capacity)
        return self._buffer

    def _create_buffer(self, capacity: int):
        moonep = require_moonep()
        group = self.device_group
        if group is None:
            raise RuntimeError("MoonEP requires an initialized EP device group")
        buf = moonep.Buffer(
            S=capacity,
            H=self.H,
            K=self.K,
            E=self.E,
            num_ep_ranks=self.R,
            token_padding=1,
            B=self.B,
            group=group,
            ffn_hidden_size=self.Hp,
            explicitly_destroy=True,
            home_layers=self.num_layers if self.inference_mode else 0,
            with_grad=not self.inference_mode,
            prefetch_layers=self.prefetch_layers,   # ★ 方案 A: slot 环形复用
            # Serial inference layers: reuse the private snapshot [NvS, H]
            # instead of allocating/freeing it per layer (see scratch note in
            # ``__init__``). Training keeps the default (fresh block, caller
            # owns its lifetime).
            reuse_scratch=self._scratch_on,
            # ★ 2026-12-17 W8A8: per-layer 权重 dtype (0=bf16, 1=int8)
            layer_weight_dtypes=(
                [0 if d == "bf16" else 1 for d in self.layer_dtypes]
                if self.inference_mode else None
            ),
        )
        logger.info(
            "MoonEP Buffer created (rank %d/%d, S=%d, H=%d, Hp=%d, K=%d, E=%d, B=%d, "
            "inference=%s, home_layers=%d, prefetch_layers=%d)",
            self.ep_rank,
            self.R,
            capacity,
            self.H,
            self.Hp,
            self.K,
            self.E,
            self.B,
            self.inference_mode,
            self.num_layers if self.inference_mode else 0,
            self.prefetch_layers,
        )
        return buf

    def layer_state(self, layer: torch.nn.Module) -> MoonEPLayerState:
        key = id(layer)
        state = self._layers.get(key)
        if state is None:
            if self.inference_mode and len(self._layers) >= self.num_layers:
                raise RuntimeError(
                    f"MoonEP received more MoE layers ({len(self._layers) + 1}) than "
                    f"moonep.num_layers={self.num_layers} (backbone + MTP draft layers "
                    "when --speculative-config enables MTP); raise num_layers or set it "
                    "to 0 for the per-layer re-upload layout."
                )
            state = MoonEPLayerState(self, self.capacity, len(self._layers))
            self._layers[key] = state
        return state

    def s_run_for(self, num_tokens: int, max_tokens_across_dp: int | None = None,
                  tp_size: int = 1) -> int:
        """运行 S (每 rank token 数) for this step.

        ``NvS_capacity`` (``self.capacity``) stays the Buffer/heap size; the
        kernel only scans the first ``s_run * K`` slots, so a 1-token decode
        step costs 1/K of a full-capacity step. ``s_run`` **must be identical
        on every rank of the EP group** — the communication regions and the
        packed ``dst`` encoding are cross-rank — so it is derived from the
        DP-reduced ``max_tokens_across_dp`` (already all-reduced by the
        framework) divided by the TP size, not from this rank's own batch.
        """
        if max_tokens_across_dp is None:
            return int(num_tokens)
        return -(-int(max_tokens_across_dp) // max(1, int(tp_size)))

    def pad_to_size(self, x: torch.Tensor, size: int) -> torch.Tensor:
        """Pad/truncate-free copy of ``x`` to exactly ``size`` rows."""
        num_tokens = x.shape[0]
        if size > self.capacity:
            raise ValueError(
                f"MoonEP static capacity exceeded: {size} tokens/rank > S={self.capacity} "
                f"(global bucket {self.capacity * self.R}). "
                "Add a larger bucket or lower max_num_batched_tokens."
            )
        if num_tokens > size:
            raise ValueError(
                f"MoonEP run size exceeded: {num_tokens} tokens/rank > s_run={size} "
                f"(capacity {self.capacity}). The DP-reduced max_tokens_across_dp / tp "
                "must cover every rank's batch."
            )
        if num_tokens == size:
            return x
        # Reuse one capacity-sized block instead of allocating a fresh padded
        # copy: the pad rows must be re-zeroed every call, but the block itself
        # never leaves the allocator segment (see ``MoonEPRuntime.scratch``).
        buf = self.scratch((size, *x.shape[1:]), x.dtype, capacity_rows=self.capacity)
        if buf is None:
            pad = x.new_zeros((size - num_tokens, *x.shape[1:]))
            return torch.cat([x, pad], dim=0)
        buf[:num_tokens].copy_(x)
        buf[num_tokens:].zero_()
        return buf


def moonep_land_weights(layer: torch.nn.Module, moe_config, quant_scheme=None) -> bool:
    """Land a MoE layer's expert shard into its MoonEP home slice.

    Called from ``process_weights_after_loading`` so the shard is resident in
    the per-layer home window (and the source parameters can be dropped) before
    vLLM profiles memory for the KV cache — the weights never need a second
    upload at forward time.

    Returns ``False`` when this layer is not on the MoonEP inference path; the
    caller then keeps vllm-ascend's normal weight layout.
    """
    cfg = get_ascend_config().moonep
    if not cfg.enable or int(getattr(cfg, "num_layers", None) or 0) <= 0:
        return False
    if not moonep_available():
        raise RuntimeError(
            "MoonEP is enabled (additional_config.moonep.enable) but the "
            "`moonep_ascend` package (MoonEP-Ascend-Infer) is not importable. "
            f"Import error: {_MOONEP_IMPORT_ERROR!r}"
        )
    if moe_config is None:
        raise RuntimeError(
            "MoonEP inference landing needs the layer's FusedMoEConfig"
        )
    if quant_scheme is not None:
        _sch = type(quant_scheme).__name__
        if _sch != "AscendW8A8DynamicFusedMoEMethod":
            raise NotImplementedError(
                f"MoonEP supports only W8A8_DYNAMIC quantized MoE layers, got {_sch}"
            )
    rt = MoonEPRuntime.get(moe_config)
    if not rt.inference_mode:
        return False
    rt.layer_state(layer).land_weights(layer)
    return True


def moonep_bind_home_weights(layer: torch.nn.Module, moe_config, quant_scheme=None) -> bool:
    """Bind a freshly created MoE layer's weights to its MoonEP home slice.

    Called from ``create_weights`` before any checkpoint data is loaded: the
    parameters' storage becomes the per-layer home rows, so vLLM's weight
    loader lands the shard in the home window directly. This is what keeps the
    resident expert-weight footprint at one copy (the home window) instead of
    parameters plus home.

    Returns ``False`` when this layer is not on the MoonEP inference path or
    its parameters are not the per-rank ``[K, N]`` shard.
    """
    cfg = get_ascend_config().moonep
    if not cfg.enable or int(getattr(cfg, "num_layers", None) or 0) <= 0:
        return False
    if not moonep_available():
        raise RuntimeError(
            "MoonEP is enabled (additional_config.moonep.enable) but the "
            "`moonep_ascend` package (MoonEP-Ascend-Infer) is not importable. "
            f"Import error: {_MOONEP_IMPORT_ERROR!r}"
        )
    if moe_config is None:
        raise RuntimeError("MoonEP weight binding needs the layer's FusedMoEConfig")
    if quant_scheme is not None:
        _sch = type(quant_scheme).__name__
        if _sch != "AscendW8A8DynamicFusedMoEMethod":
            raise NotImplementedError(
                f"MoonEP supports only W8A8_DYNAMIC quantized MoE layers, got {_sch}"
            )
    rt = MoonEPRuntime.get(moe_config)
    if not rt.inference_mode:
        return False
    return rt.layer_state(layer).bind_parameter_views(layer)
