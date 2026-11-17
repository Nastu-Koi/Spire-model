"""Fixed-frame pipeline timing: no games and no parameter updates."""

import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from main.encoding.representation import observation, forget
from main.encoding.vocabulary import Vocabulary
from main.encoding.batch import collate
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import prepare_decisions
from main.play.wire import Sent, pack, unpack, tables


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    frames = json.loads(Path(args.frames).read_text())
    config = ModelConfig()
    vocab = Vocabulary.from_frames(frames, config)
    model = PolicyNetwork(config).to(args.device).eval()

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    def measure(fn, n=None):
        fn()
        sync()
        times = []
        for _ in range(n or args.repeat):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - start) * 1000)
        return dict(
            median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times)
        )

    result = dict(
        device=args.device,
        torch=str(torch.__version__),
        frames=len(frames),
        parameters=sum(p.numel() for p in model.parameters()),
        timings={},
    )
    if args.device == "cuda":
        result["gpu"] = torch.cuda.get_device_name()
    result["timings"]["parse_warm"] = measure(
        lambda: [observation(f, **vocab.reading) for f in frames]
    )

    def cold():
        forget()
        return [observation(f, **vocab.reading) for f in frames]

    result["timings"]["parse_cold"] = measure(cold)
    obs, decisions = prepare_decisions(vocab, frames)
    result["timings"]["pack_cpu"] = measure(lambda: collate(obs, vocab))
    result["timings"]["copy_device"] = measure(lambda: decisions.to(args.device))
    sent = Sent(0)
    table = tables(model, 1)
    message = pack(decisions, obs, sent)
    with torch.no_grad():
        model.choose(unpack([message], table)[0], sample=False)

    def wire():
        message = pack(decisions, obs, sent)
        return unpack([message], table)[0]

    result["timings"]["wire_warm"] = measure(wire)
    device = decisions.to(args.device)
    one = prepare_decisions(vocab, frames[:1])[1].to(args.device)

    def forward(batch):
        with torch.no_grad():
            return model.choose(batch, sample=False, distributions=True)

    result["timings"]["forward_batch"] = measure(lambda: forward(device))
    result["timings"]["forward_single"] = measure(lambda: forward(one))
    result["timings"]["forward_cached"] = measure(lambda: forward(wire()))

    def backward():
        model.train()
        model.zero_grad(set_to_none=True)
        logits = model.choose(device, sample=False, distributions=True)[-1]
        loss = -logits[:, 0].mean()
        loss.backward()
        model.eval()

    result["timings"]["forward_backward"] = measure(backward, 3)
    if args.trace:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if args.device == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(
            activities=activities, record_shapes=True
        ) as profile:
            forward(device)
            sync()
        profile.export_chrome_trace(str(args.trace))
        result["operators"] = profile.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=12
        )
    if args.device == "cuda":
        result["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames", default="checkpoints/backups/20261118-pre-rebuild/frames.json"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace")
    run(parser.parse_args())
