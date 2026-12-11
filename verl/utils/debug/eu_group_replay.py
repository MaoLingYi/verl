"""Bounded actual-F cache and strict Legacy-chunk replay for complete prompt groups."""
from __future__ import annotations

from dataclasses import dataclass
import time

import torch


@dataclass(frozen=True)
class GroupReplayPlan:
    group_rows: tuple[int, ...]
    layers: int
    hidden_size: int
    topk: int
    chunk_rows: int
    arena_rows: int
    tail_capacity: int
    slot_rows: int
    async_prefetch: bool

    @classmethod
    def build(cls, group_rows, layers, hidden_size, topk, staging_mib, async_prefetch):
        from .eu_derpo import _staging_chunk_rows

        rows = tuple(int(value) for value in group_rows)
        if not rows or min(rows) < 0 or min(layers, hidden_size, topk) < 1:
            raise ValueError("Invalid EU-DERPO group replay geometry")
        chunk = _staging_chunk_rows(staging_mib, hidden_size, topk)
        remainder = high = 0
        for group_size in rows[:-1]:
            remainder = (remainder + group_size) % chunk
            high = max(high, remainder)
        return cls(rows, layers, hidden_size, topk, chunk, max(rows), high,
                   min(sum(rows), chunk), bool(async_prefetch))

    @property
    def arena_hidden_bytes(self):
        return self.arena_rows * self.layers * self.hidden_size * 2

    @property
    def tail_hidden_bytes(self):
        return self.tail_capacity * self.layers * self.hidden_size * 2

    @property
    def payload_bytes(self):
        return self.arena_hidden_bytes + self.tail_hidden_bytes

    @property
    def arena_support_bytes(self):
        return self.arena_rows * self.layers * self.topk

    @property
    def tail_support_bytes(self):
        return self.tail_capacity * self.layers * self.topk

    @property
    def tail_coefficient_bytes(self):
        return 4 * self.tail_support_bytes

    @property
    def slots(self):
        return 2 if self.async_prefetch else 1

    @property
    def pinned_bytes(self):
        return self.slots * self.slot_rows * (2 * self.hidden_size + 5 * self.topk)

    @property
    def gpu_staging_bytes(self):
        return self.pinned_bytes

    @property
    def nonpayload_bytes(self):
        return self.arena_support_bytes + self.tail_support_bytes + self.tail_coefficient_bytes + self.pinned_bytes


def _router_workspace_bytes(rows, width, experts, topk, gating_bytes, weight_bytes, normalized_sigmoid=False):
    """Sizes of known replay temporaries, summed across phases, excluding TE scratch.

    The exported MCore 0.16 backward allocates dX even for a detached input.
    The working-set estimate is separate from observed allocator peaks. Tensors
    from different phases need not be live together.
    """
    edges = rows * topk
    dtype_conversion = gating_bytes != weight_bytes
    support_long = edges * 8
    logits_and_grad_output = 2 * rows * experts * gating_bytes
    # Gather, FP32 cast/log-q/product and two FP32 selected-backward arrays.
    selected_loss = edges * (2 * gating_bytes + 5 * 4)
    if normalized_sigmoid:
        # FP32 logsigmoid output, saved buffer and selected-input gradient.
        selected_loss += edges * 3 * 4
    dx = rows * width * gating_bytes
    dw = experts * width * gating_bytes
    # Staging always stores the original BF16 capture; the FP32 control casts it
    # before calling gating. The production BF16 weight needs no such copy.
    conversion = rows * width * weight_bytes if weight_bytes != 2 else 0
    if dtype_conversion:
        # Converted input and weight used by the GEMMs, and returned dX/dW casts.
        conversion += (rows + experts) * width * (gating_bytes + weight_bytes)
    grad_check_and_fp32_add = experts * width * (1 + 4)
    return (support_long + logits_and_grad_output + selected_loss + dx + dw
            + conversion + grad_check_and_fp32_add)


def _storage(rows, plan, device, *, pinned=False):
    return tuple(
        torch.empty((rows, width), dtype=dtype, device=device, pin_memory=pinned)
        for width, dtype in ((plan.hidden_size, torch.bfloat16), (plan.topk, torch.uint8),
                             (plan.topk, torch.float32))
    )


class _TransferSlot:
    def __init__(self, plan, device, copy_stream):
        self.host = _storage(plan.slot_rows, plan, "cpu", pinned=device.type == "cuda")
        self.inputs = _storage(plan.slot_rows, plan, device) if device.type == "cuda" else self.host
        if copy_stream is not None:
            for tensor in self.inputs:
                tensor.record_stream(copy_stream)
        self.ready = self.done = self.timing = None


class GroupRouterReplay:
    """One active group per SP owner; carry the exact per-layer Legacy row suffix.

    capture() uses minibatch-global SP row offsets. close_group() receives group-local
    teacher row indices for the owner rows. Only the caller may reduce or merge gradients.
    """

    def __init__(self, plan, routers, lambda_u, local_batch_size, normalized_sigmoid=False):
        self.plan = plan
        self.routers = tuple(routers)
        self.lambda_u = float(lambda_u)
        self.normalized_sigmoid = normalized_sigmoid
        self.local_batch_size = int(local_batch_size)
        if len(self.routers) != plan.layers or self.local_batch_size <= 0:
            raise ValueError("EU-DERPO group replay parameter geometry mismatch")
        self.device = self.routers[0].weight.device
        self.cuda = self.device.type == "cuda"
        self.copy_stream = None
        self.slots = []
        self.timing_pool = []
        self.timing_cursor = 0
        self.groups_completed = self.row_base = self.tail_rows = 0
        self.payloads_released = False
        self.captured = [0] * plan.layers
        self._consumed = [0] * plan.layers
        self.chunk_objectives = [[] for _ in self.routers]
        self.accumulators = []
        self._metrics = {
            "max_active_groups": 0, "tail_peak_bytes": 0, "hidden_logical_capture_bytes": 0,
            "d2h_capture_bytes": 0, "d2h_capture_seconds": 0.0,
            "hidden_d2h_bytes": 0, "hidden_h2d_bytes": 0, "h2d_replay_bytes": 0, "h2d_copy_seconds": 0.0, "cpu_pack_seconds": 0.0,
            "host_slot_reuse_wait_seconds": 0.0, "gpu_slot_reuse_wait_seconds": 0.0,
            "copy_ready_wait_seconds": 0.0, "router_vjp_seconds": 0.0,
            "group_aux_replay_seconds": 0.0, "max_gpu_chunk_bytes": 0,
            "router_workspace_estimated_bytes_excluding_te": 0,
        }
        self.arena_hidden = self.arena_support = None
        self.tail_hidden = self.tail_support = self.tail_coefficient = None
        self.compute_stream = None
        try:
            if self.cuda:
                self.compute_stream = torch.cuda.current_stream(self.device)
            if self.cuda and plan.async_prefetch:
                self.copy_stream = torch.cuda.Stream(device=self.device)
            shape = (plan.layers, plan.arena_rows)
            tail = (plan.layers, plan.tail_capacity)
            self.arena_hidden = torch.empty((*shape, plan.hidden_size), device="cpu", dtype=torch.bfloat16)
            self.arena_support = torch.empty((*shape, plan.topk), device="cpu", dtype=torch.uint8)
            self.tail_hidden = torch.empty((*tail, plan.hidden_size), device="cpu", dtype=torch.bfloat16)
            self.tail_support = torch.empty((*tail, plan.topk), device="cpu", dtype=torch.uint8)
            self.tail_coefficient = torch.empty((*tail, plan.topk), device="cpu", dtype=torch.float32)
            self.slots = [_TransferSlot(plan, self.device, self.copy_stream) for _ in range(plan.slots)]
            if self.copy_stream is not None:
                # Input slots were allocated on the actor stream, including allocator reuse.
                self.copy_stream.wait_stream(self.compute_stream)
            self.accumulators = [torch.zeros_like(r.weight, dtype=torch.float32) for r in self.routers]
        except BaseException:
            self.clear()
            raise

    @property
    def complete(self):
        return self.groups_completed == len(self.plan.group_rows)

    @property
    def consumed_by_layer(self):
        return tuple(self._consumed)

    @torch.no_grad()
    def capture(self, layer, start, end, selected_hidden, selected_support):
        if self.payloads_released or self.complete:
            raise RuntimeError("EU-DERPO group payload is closed")
        lo, hi = int(start) - self.row_base, int(end) - self.row_base
        rows = hi - lo
        if (self.captured[layer] != lo or not 0 <= lo <= hi <= self.plan.group_rows[self.groups_completed]
                or selected_hidden.shape != (rows, self.plan.hidden_size)
                or selected_support.shape != (rows, self.plan.topk)
                or selected_hidden.dtype != torch.bfloat16):
            raise RuntimeError("EU-DERPO actual-F group rows, dtype or cursor mismatch")
        started = time.perf_counter()
        self.arena_hidden[layer, lo:hi].copy_(selected_hidden.detach(), non_blocking=False)
        # Use the same device-side uint8 conversion as Legacy before D2H.
        self.arena_support[layer, lo:hi].copy_(selected_support.detach().to(torch.uint8), non_blocking=False)
        self.captured[layer] = hi
        hidden_bytes = selected_hidden.numel() * selected_hidden.element_size()
        self._metrics["hidden_logical_capture_bytes"] += hidden_bytes
        if selected_hidden.is_cuda:
            self._metrics["hidden_d2h_bytes"] += hidden_bytes
        self._metrics["max_active_groups"] = 1
        if selected_hidden.device.type == "cuda":
            self._metrics["d2h_capture_bytes"] += rows * (self.plan.hidden_size * 2 + self.plan.topk)
            self._metrics["d2h_capture_seconds"] += time.perf_counter() - started

    def _pack_arena(self, out, layer, begin, end, row_ids, stats, normalized, total_active):
        from .eu_derpo import _build_edge_coefficients

        support = self.arena_support[layer, begin:end]
        coeff = _build_edge_coefficients(stats, normalized, total_active, row_ids[begin:end],
                                         layer, support, self.local_batch_size)
        for dst, value in zip(out, (self.arena_hidden[layer, begin:end], support, coeff)):
            dst.copy_(value)

    def _fill(self, host, layer, offset, length, teacher):
        # Each logical chunk consists of at most two contiguous sources, in Legacy order.
        n_tail = max(0, min(length, self.tail_rows - offset))
        if n_tail:
            for dst, buf in zip(host, (self.tail_hidden, self.tail_support, self.tail_coefficient)):
                dst[:n_tail].copy_(buf[layer, offset:offset + n_tail])
        if length > n_tail:
            lo = offset + n_tail - self.tail_rows
            hi = lo + length - n_tail
            self._pack_arena(tuple(dst[n_tail:length] for dst in host), layer, lo, hi, *teacher)

    def _submit(self, slot, job, teacher):
        layer, offset, length = job
        if self.copy_stream is not None and slot.ready is not None:
            # Host writes cannot be ordered by cudaStreamWaitEvent.
            started = time.perf_counter()
            if not slot.ready.query():
                slot.ready.synchronize()
            self._metrics["host_slot_reuse_wait_seconds"] += time.perf_counter() - started
        started = time.perf_counter()
        self._fill(slot.host, layer, offset, length, teacher)
        self._metrics["cpu_pack_seconds"] += time.perf_counter() - started
        if not self.cuda:
            return ()
        stream = self.copy_stream if self.copy_stream is not None else self.compute_stream
        if self.timing_cursor == len(self.timing_pool):
            # Reuse these events for the next group after the single scalar drain.
            self.timing_pool.append(tuple(torch.cuda.Event(enable_timing=True) for _ in range(6)))
        slot.timing = self.timing_pool[self.timing_cursor]
        self.timing_cursor += 1
        reuse_begin, copy_begin, ready = slot.timing[:3]
        with torch.cuda.stream(stream):
            reuse_begin.record(stream)
            if self.copy_stream is not None and slot.done is not None:
                stream.wait_event(slot.done)
            copy_begin.record(stream)
            for gpu, cpu in zip(slot.inputs, slot.host):
                gpu[:length].copy_(cpu[:length], non_blocking=self.copy_stream is not None)
            ready.record(stream)
            slot.ready = ready
        self._metrics["hidden_h2d_bytes"] += length * self.plan.hidden_size * 2
        self._metrics["h2d_replay_bytes"] += length * (2 * self.plan.hidden_size + 5 * self.plan.topk)
        return (reuse_begin, copy_begin, slot.ready)

    def _vjp(self, slot, job, invalid):
        from .eu_derpo import _selected_support_loss

        layer, _, size = job
        weight = self.routers[layer].weight
        if weight.device != self.device:
            raise RuntimeError("EU-DERPO Router left its original replay device")
        started = time.perf_counter()
        if self.cuda:
            wait_begin, compute_begin, done = slot.timing[3:]
            wait_begin.record(self.compute_stream)
            if self.copy_stream is not None:
                self.compute_stream.wait_event(slot.ready)
            compute_begin.record(self.compute_stream)
        hidden, support, coeff = (buf[:size] for buf in slot.inputs)
        with torch.enable_grad():
            logits = self.routers[layer]._verl_eu_derpo_original_gating(hidden.to(weight.dtype))
            support_long = support.long()
            loss, objective = _selected_support_loss(logits, support_long, coeff, self.lambda_u,
                                                     normalized_sigmoid=self.normalized_sigmoid)
            grad, = torch.autograd.grad(loss, (weight,), create_graph=False, retain_graph=False,
                                        allow_unused=False)
        with torch.no_grad():
            invalid.logical_or_(~(torch.isfinite(loss) & torch.isfinite(grad).all()))
            self.accumulators[layer].add_(grad.float())
        self._consumed[layer] += size
        if self.cuda:
            done.record(self.compute_stream)
            slot.done = done
            # Count explicit transient tensors including conversion, logits, VJP outputs.
            # TE allocator workspace and internal dX remain outside this observable sum.
            nbytes = sum(t.numel() * t.element_size() for t in (support_long, logits, grad))
            self._metrics["max_gpu_chunk_bytes"] = max(self._metrics["max_gpu_chunk_bytes"], nbytes)
            estimate = _router_workspace_bytes(
                size, self.plan.hidden_size, logits.shape[-1], self.plan.topk,
                logits.element_size(), weight.element_size(), self.normalized_sigmoid,
            )
            key = "router_workspace_estimated_bytes_excluding_te"
            self._metrics[key] = max(self._metrics[key], estimate)
            compute_events = (wait_begin, compute_begin, slot.done)
        else:
            self._metrics["router_vjp_seconds"] += time.perf_counter() - started
            compute_events = ()
        return objective.detach(), compute_events

    def _keep_suffix(self, group_size, consumed, teacher):
        if consumed == 0:
            # Old tail survived in its own storage. Append the complete new suffix.
            dest, source = self.tail_rows, 0
        else:
            dest, source = 0, consumed - self.tail_rows
        count = group_size - source
        if dest + count > self.plan.tail_capacity:
            raise RuntimeError("EU-DERPO Legacy remainder exceeded its planned storage")
        if count:
            for layer in range(self.plan.layers):
                targets = tuple(buf[layer, dest:dest + count] for buf in
                                (self.tail_hidden, self.tail_support, self.tail_coefficient))
                self._pack_arena(targets, layer, source, group_size, *teacher)
        self.tail_rows = dest + count
        tail_bytes = self.tail_rows * self.plan.layers * (self.plan.hidden_size * 2 + self.plan.topk * 5)
        self._metrics["tail_peak_bytes"] = max(self._metrics["tail_peak_bytes"], tail_bytes)

    def close_group(self, stats, normalized, total_active, local_sample_rows):
        if self.complete or self.payloads_released:
            raise RuntimeError("EU-DERPO duplicate close of group replay")
        if self.cuda and torch.cuda.current_stream(self.device) != self.compute_stream:
            raise RuntimeError("EU-DERPO group replay left the actor's compute stream")
        group_size = self.plan.group_rows[self.groups_completed]
        if any(n != group_size for n in self.captured) or local_sample_rows.shape != (group_size,):
            raise RuntimeError("EU-DERPO incomplete group capture or provenance")
        started = time.perf_counter()
        teacher = (local_sample_rows, stats, normalized, total_active)
        available = self.tail_rows + group_size
        final = self.groups_completed + 1 == len(self.plan.group_rows)
        chunk = self.plan.chunk_rows
        consumed = available if final else available - available % chunk
        jobs = ((layer, offset, min(chunk, consumed - offset)) for layer in range(self.plan.layers)
                for offset in range(0, consumed, chunk))
        invalid = torch.zeros((), dtype=torch.bool, device=self.device)
        values, layer_order, timings = [], [], []
        # At most one future job. Submit it before launching this job's serial VJP.
        # The synchronous variant runs the same iterator and packs exactly the same rows.
        job = next(jobs, None)
        idx = 0
        if job is not None:
            timing = self._submit(self.slots[idx], job, teacher)
        while job is not None:
            following = next(jobs, None)
            other = (idx + 1) % len(self.slots)
            if following is not None and len(self.slots) == 2:
                future_timing = self._submit(self.slots[other], following, teacher)
            value, vjp_events = self._vjp(self.slots[idx], job, invalid)
            values.append(value)
            layer_order.append(job[0])
            if self.cuda:
                timings.append((*timing, *vjp_events))
            if following is not None and len(self.slots) == 1:
                future_timing = self._submit(self.slots[other], following, teacher)
            if following is not None:
                timing = future_timing
            job, idx = following, other
        if values:
            # One device-to-host read per group gives exact individual Legacy FP32
            # chunk scalars, finite status, and a completion boundary for event timing.
            scalars = torch.stack([*values, invalid.float()]).detach().cpu().tolist()
            if scalars.pop():
                raise FloatingPointError("EU-DERPO group Router replay produced a non-finite VJP")
            for layer, value in zip(layer_order, scalars):
                self.chunk_objectives[layer].append(value)
            for reuse, begin, ready, wait, vjp, done in timings:
                self._metrics["gpu_slot_reuse_wait_seconds"] += reuse.elapsed_time(begin) / 1000
                self._metrics["h2d_copy_seconds"] += begin.elapsed_time(ready) / 1000
                self._metrics["copy_ready_wait_seconds"] += wait.elapsed_time(vjp) / 1000
                self._metrics["router_vjp_seconds"] += vjp.elapsed_time(done) / 1000
        # Every submitted transfer and consumer has completed at the scalar drain.
        # Drop slot dependencies before the same timing events are re-recorded.
        for slot in self.slots:
            slot.ready = slot.done = slot.timing = None
        self.timing_cursor = 0
        if final:
            self.tail_rows = 0
        else:
            pack_started = time.perf_counter()
            self._keep_suffix(group_size, consumed, teacher)
            self._metrics["cpu_pack_seconds"] += time.perf_counter() - pack_started
        self.groups_completed += 1
        self.row_base += group_size
        self.captured = [0] * self.plan.layers
        self._metrics["group_aux_replay_seconds"] += time.perf_counter() - started

    def objective(self):
        if not self.complete:
            raise RuntimeError("EU-DERPO group objective requested before all chunks")
        value = 0.0
        for chunks in self.chunk_objectives:
            for scalar in chunks:
                value += scalar
        return value

    def metrics(self):
        p = self.plan
        return {
            **self._metrics, "group_slots_completed": self.groups_completed,
            "group_arena_allocated_bytes": p.arena_hidden_bytes + p.arena_support_bytes,
            "tail_allocated_bytes": p.tail_hidden_bytes + p.tail_support_bytes + p.tail_coefficient_bytes,
            "resident_hidden_high_water_bytes": p.payload_bytes,
            "resident_hidden_bytes": 0 if self.payloads_released else p.payload_bytes,
            "pinned_staging_bytes": p.pinned_bytes if self.cuda else 0,
            "gpu_staging_bytes": p.gpu_staging_bytes if self.cuda else 0,
            "auxiliary_accumulator_bytes": sum(t.numel() * t.element_size() for t in self.accumulators),
        }

    def _drop_payloads(self):
        self.arena_hidden = self.arena_support = None
        self.tail_hidden = self.tail_support = self.tail_coefficient = None
        self.slots.clear()
        self.timing_pool.clear()
        self.copy_stream = None
        self.payloads_released = True

    def release_payloads(self):
        if not self.complete or self.tail_rows:
            raise RuntimeError("EU-DERPO attempted to release unconsumed group rows")
        self._drop_payloads()

    def clear(self):
        # An exception can interrupt copy submission before a ready/done event has
        # been recorded. Drain the two known streams before dropping their buffers.
        try:
            if not self.payloads_released and self.cuda:
                try:
                    if self.copy_stream is not None:
                        self.copy_stream.synchronize()
                finally:
                    if self.compute_stream is not None:
                        self.compute_stream.synchronize()
        finally:
            self._drop_payloads()
            self.accumulators.clear()
            self.chunk_objectives.clear()
