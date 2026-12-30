"""One independent CUDA context per process, private immutable inputs via mmap."""

import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path("/tmp/baker")
OUT = Path("/app/output")
sys.path.insert(0, str(WORK))


def check():
    if (WORK / "STOP").exists() or time.time() - float(os.environ["START"]) >= int(
        os.environ["LIMIT"]
    ) - 37:
        raise InterruptedError("STOP")


def publish(p, obj):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, allow_nan=False))
    t.replace(p)


def toolkit():
    if not shutil.which("nvcc"):
        compiler = next(WORK.glob("tools/nvidia/*/bin/nvcc"), None)
        if compiler is None:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--target",
                    str(WORK / "tools"),
                    "--no-cache-dir",
                    "--no-deps",
                    "nvidia-cuda-nvcc==13.0.88",
                    "nvidia-cuda-runtime==13.0.88",
                    "nvidia-cuda-crt==13.0.88",
                    "nvidia-nvvm==13.0.88",
                    "nvidia-cuda-cccl==13.0.85",
                ],
                check=True,
                timeout=120,
            )
            compiler = next(WORK.glob("tools/nvidia/*/bin/nvcc"))
        os.environ["CUDACXX"] = str(compiler)
        os.environ["PATH"] = str(compiler.parent) + ":" + os.environ["PATH"]


def compile_kernels():
    from fast_sym_v3 import sm90_address, wy_dual
    from fast_sym_v3.sm90_frontend import native as front
    from fast_sym_v3.sm90_scan import native as scan

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(lambda m: m.load_extension(), (front, scan, sm90_address, wy_dual))
        )


def direct(m, x):
    ids = x[:2, :256].contiguous().clone()
    ids[1, 109:] = ids[0, 109:]
    ids[:, 109] = 156891
    trace = []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(ids, direct=True, trace=trace)
    diff = float((y[0, 109:] - y[1, 109:]).abs().max())
    assert len(trace) == 20 and diff == 0 and torch.isfinite(y).all()
    return {
        "layers": len(trace),
        "fallbacks": 20 - len(trace),
        "post_bos_max_diff": diff,
    }


def stable(engine, x):
    ids = x[:1, :192]
    ref = engine.new_state(1)

    def decode(tokens, state):
        out = []
        for tok in tokens.unbind(1):
            check()
            out.append(engine.decode_step(tok, state, logits=False).hidden.clone())
        return torch.stack(out, 1)

    oracle = decode(ids, ref)
    prefix = engine.prefill(
        ids[:, :64], token_order=True, return_all_hidden=True, logits=False
    )
    stitched = torch.cat((prefix.hidden, decode(ids[:, 64:], prefix.state)), dim=1)
    diff = float((stitched - oracle).abs().max())
    same = all(
        torch.equal(a, b)
        for a, b in zip(ref.tensors(), prefix.state.tensors(), strict=True)
    )
    assert diff == 0 and same
    return {"stable_diff": diff, "state_equal": same, "prefix": 64, "suffix": 128}


def timed(fn, n, groups=5):
    times = []
    for _ in range(groups):
        check()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) / n)
    return statistics.median(times)


def serving(engine, ids):
    # Untied head, including full-vocab argmax. Forced decode excludes tokenization.
    head = engine.model.lm_head.bfloat16()

    def scores(x):
        return head(x.bfloat16())

    out = {
        "kv_cache_bytes": 0,
        "fp8": "native Born engine accepts BF16/FP32 only",
        "prefill": {},
        "decode": {},
        "state_bytes": {},
    }
    for n in [512, 2048, 4096]:
        x = ids.flatten()[:n].view(1, n)
        state = engine.new_state(1)

        def run(x=x, state=state):
            return scores(engine.prefill(x, state.zero_(), logits=False).hidden)

        assert torch.isfinite(run()).all()
        out["prefill"][n] = n / timed(run, 3)
    for b in [1, 16, 64]:
        state = engine.new_state(b)
        out["state_bytes"][b] = state.nbytes
        tok = ids.flatten()[:b].contiguous()

        def step(tok=tok, state=state):
            return scores(engine.decode_step(tok, state, logits=False).hidden).argmax(
                -1
            )

        graph, output = engine._capture(step)
        graph.replay()
        assert output.shape == (b,)
        out["decode"][b] = b / timed(graph.replay, 32)
        del graph, output
    return out


def refresh(mounted, ids, m):
    # Project a real 64-token outgoing state, using only preallocated buffers.
    from fast_sym_v3.infer import SymV3InferenceEngine
    from socket_wy import project

    e = SymV3InferenceEngine(m, macro_chunk=64)
    st = e.prefill(ids[:1, :64], logits=False).state
    x = torch.stack([torch.stack([l.s_r[0], l.s_i[0]]) for l in st.layers]).float()
    ref = project(
        torch.complex(x[:, 0], x[:, 1]), torch.complex(mounted[:, 0], mounted[:, 1])
    )[0]
    scratch = torch.empty_like(x)
    denom = mounted.square().sum((1, 3, 4), keepdim=True).add_(1e-12)
    alpha = torch.empty_like(denom)
    dest = torch.empty_like(x)

    def run():
        torch.mul(x, mounted, out=scratch)
        torch.sum(scratch, dim=(1, 3, 4), keepdim=True, out=alpha)
        alpha.div_(denom).clamp_(0, 1).neg_().add_(1)
        torch.addcmul(x, mounted, alpha, out=dest)

    run()
    err = float((torch.complex(dest[:, 0], dest[:, 1]) - ref).abs().max())
    assert err < 1e-4
    graph, _ = e._capture(run)
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    ms = timed(graph.replay, 100) * 1000
    count = torch.cuda.memory_stats()["allocation.all.allocated"] - before
    assert count == 0
    return {
        "projection_ms": ms,
        "projection_allocations": count,
        "projection_max_diff": err,
    }


def planes(a, b):
    return (a @ b).view(20, 32, 2, 64, 128).transpose(1, 2).contiguous()


def nll(model, ids, state, trace=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(ids[:, :64], states=state, trace=trace)
        logits = model.lm_head(h)
        return torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), ids[:, 1:65].flatten()
        )


def init(model, ids):
    from socket_wy import scan

    trace = []
    baseline = nll(model, ids, None, trace)
    zero = torch.zeros((32, 64, 128), device="cuda", dtype=torch.complex64)
    means = []
    for args in trace:
        final = scan(args, zero)[1].mean(0)
        means.append(torch.cat((final.real, final.imag), 1))
    full = torch.stack(means).reshape(-1, 128, 128)
    # A rank-8 factorization keeps even the worst-case v1 file under 1.8 MiB.
    u, s, v = torch.linalg.svd(full, full_matrices=False)
    scale = s[:, :8].sqrt()
    a = (u[:, :, :8] * scale[:, None, :]).contiguous()
    b = (v[:, :8] * scale[:, :, None]).contiguous()
    return float(baseline), a, b, planes(a, b)


def update(model, ids, a, b, opt, anchor):
    opt.zero_grad(set_to_none=True)
    state = planes(a, b)
    loss = nll(model, ids, state) + 0.01 * (state - anchor).square().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([a, b], 1.0, error_if_nonfinite=True)
    assert torch.isfinite(loss) and torch.isfinite(norm)
    opt.step()
    return float(loss.detach()), float(norm)


def optimize(model, ids, steps, rank, key="warmup"):
    global processed
    with torch.no_grad():
        baseline, a, b, anchor = init(model, ids)
    a.requires_grad_()
    b.requires_grad_()
    opt = torch.optim.Adam([a, b], lr=0.003, fused=True)
    for i in range(steps):
        check()
        opt.param_groups[0]["lr"] = 0.003 * (
            0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / max(1, steps - 1)))
        )
        loss, norm = update(model, ids, a, b, opt, anchor)
        publish(
            OUT / f"progress{rank}.json",
            {
                "name": key,
                "step": i + 1,
                "loss": loss,
                "grad_norm": norm,
                "total_steps": steps,
            },
        )
        processed += ids.shape[0] * 64
        publish(WORK / f"status{rank}", processed)
    return baseline, planes(a.detach(), b.detach())


def bake_chip(model, ids, tau, key, steps, rank):
    import chip

    torch.cuda.synchronize()
    begin = time.monotonic()
    baseline, state = optimize(model, ids, steps, rank, key)
    check()
    path = OUT / key
    h = chip.pack(path, state, tau, target=0.985)
    restored = chip.unpack(path, "cuda")
    energy = 1 - float((restored - state).square().sum() / state.square().sum())
    with torch.no_grad():
        mounted = float(nll(model, ids, restored))
    assert math.isfinite(mounted + baseline + energy)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    finish = time.monotonic()
    result = {
        "name": key,
        "steps": steps,
        "rank": rank,
        "seconds": finish - begin,
        "finish": finish,
        "sha": digest,
        "mib": path.stat().st_size / 2**20,
        "energy": energy,
        "zero": baseline,
        "mounted": mounted,
        "reduction": baseline - mounted,
        "max_rank": max(h["ranks"]),
    }
    return result, restored


def work(rank, mode):
    from core import Core
    from fast_sym_v3.infer import SymV3InferenceEngine

    torch.cuda.set_device(0)
    torch.manual_seed(20261230)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    gpu = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    assert "H200" in gpu.name and gpu.total_memory > 130 * 2**30
    info = {
        "gpu": gpu.name,
        "mib": gpu.total_memory // 2**20,
        "sm": list(torch.cuda.get_device_capability()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    with torch.device("cuda"):
        m = Core().eval().requires_grad_(False)
    m.load_state_dict(
        torch.load(WORK / "core.pt", map_location="cpu", weights_only=True, mmap=True),
        strict=True,
    )
    x = torch.tensor(json.loads((WORK / "passages.json").read_bytes()), device="cuda")
    tau = json.loads((WORK / "half_life.json").read_bytes())["tau"]
    if rank == 0:
        info.update(direct(m, x))
        with torch.no_grad():
            e = SymV3InferenceEngine(m, macro_chunk=2048)
            assert e.fast
            info.update(stable(e, x))
            if mode == "main":
                info.update(serving(e, x))
            del e
    check()
    if mode == "main":
        optimize(m, x[:4], 2, rank)
    torch.cuda.empty_cache()
    publish(WORK / f"ready{rank}.json", info)
    for line in sys.stdin:
        jobs = json.loads(line)
        for i, key, steps in jobs:
            check()
            r, restored = bake_chip(m, x[4 * i : 4 * i + 4], tau, key, steps, rank)
            if key == "w1-s16-i5.linga2c" and mode == "main":
                with torch.no_grad():
                    r.update(refresh(restored, x, m))
                torch.cuda.empty_cache()
            publish(WORK / (key + ".json"), r)


if __name__ == "__main__":
    import torch

    print(
        "torch",
        torch.__version__,
        "CUDA",
        torch.version.cuda,
        "nvcc",
        shutil.which("nvcc"),
        "g++",
        shutil.which("g++"),
        flush=True,
    )
    toolkit()

    if sys.argv[1] == "compile":
        compile_kernels()
    else:
        rank = int(sys.argv[1])
        processed = 0
        try:
            work(rank, sys.argv[2])
        except Exception as exc:  # noqa: BLE001 - persist worker errors for supervisor
            traceback.print_exc()
            publish(
                WORK / f"error{rank}.json",
                {
                    "oom": isinstance(exc, torch.cuda.OutOfMemoryError),
                    "message": type(exc).__name__ + " " + str(exc)[:600],
                },
            )
