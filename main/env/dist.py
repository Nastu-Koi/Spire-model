"""Process-group lifecycle and collectives for explicitly sharded replay training."""

import os
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device | None = None

    @property
    def is_distributed(self):
        return self.world_size > 1

    @property
    def is_main(self):
        return self.rank == 0


SINGLE = DistContext()


def current_context() -> DistContext:
    if not dist.is_available() or not dist.is_initialized():
        return SINGLE
    rank = dist.get_rank()
    local = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local}" if dist.get_backend() == "nccl" else "cpu")
    return DistContext(rank, dist.get_world_size(), local, device)


def init_distributed(device) -> DistContext:
    device = torch.device(device)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world <= 1:
        return DistContext(device=device)
    rank = int(os.environ["RANK"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(local)
    if not dist.is_initialized():
        kwargs = {}
        if cuda:
            kwargs["device_id"] = torch.device(f"cuda:{local}")
        try:
            dist.init_process_group(backend="nccl" if cuda else "gloo", **kwargs)
        except TypeError:
            dist.init_process_group(backend="nccl" if cuda else "gloo")
    return DistContext(rank, world, local, torch.device(f"cuda:{local}" if cuda else "cpu"))


def destroy_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier(ctx):
    if ctx.is_distributed:
        dist.barrier()


def broadcast_object(obj, ctx, src=0):
    if not ctx.is_distributed:
        return obj
    payload = [obj]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def all_gather_object(obj, ctx):
    if not ctx.is_distributed:
        return [obj]
    result = [None] * ctx.world_size
    dist.all_gather_object(result, obj)
    return result


def all_reduce_tensor(tensor, ctx, op=dist.ReduceOp.SUM):
    if ctx.is_distributed:
        dist.all_reduce(tensor, op=op)
    return tensor


@torch.no_grad()
def all_reduce_grads(parameters, ctx):
    if not ctx.is_distributed:
        return
    params = [p for p in parameters if p.requires_grad]
    groups = defaultdict(list)
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        groups[p.grad.device, p.grad.dtype].append(p.grad)
    for grads in groups.values():
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        for grad, reduced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            grad.copy_(reduced)
