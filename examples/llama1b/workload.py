"""Check a Llama-3.2-1B single-token Megakernel launch against the upstream PyVM."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.extension import ProfileOptions, parse_profile_options

if TYPE_CHECKING:
    import torch


DEFAULT_PROFILE = ProfileOptions('megakernel2mk', Path('llama1b_trace_out'), 4096,
                                 events=Path(__file__).with_name('events.cuh'))


def compare_tensor(name: str, reference: torch.Tensor, result: torch.Tensor) -> dict[str, float]:
    """Apply the K09 single-token error tolerances to one output tensor."""
    import torch

    ref, actual = reference.float().flatten(), result.float().flatten()
    diff = (ref - actual).abs()
    cosine = torch.nn.functional.cosine_similarity(actual, ref, dim=0).item()
    mean, maximum = diff.mean().item(), diff.max().item()
    metrics = {'cosine': cosine, 'mean_abs': mean, 'max_abs': maximum}
    if not (cosine >= 0.999 and mean <= 0.035 and maximum <= 0.20):
        raise ValueError(f'{name} failed PyVM comparison: {metrics}')
    if name == 'logits' and ref.argmax() not in actual.topk(5).indices:
        raise ValueError('PyVM top token absent from the five highest megakernel logits')
    return metrics


def run_decode(model_dir: Path, mk_dir: Path, position: int = 19, seed: int = 0, warmup: int = 1, *,
               use_profiler: bool = False, profile: ProfileOptions = DEFAULT_PROFILE) -> None:
    """Check one token against PyVM with optional recording on the final launch."""
    if warmup < 0 or not 0 <= position < 16384:
        raise ValueError('Expected nonnegative warmup and a position in [0, 16384)')
    if use_profiler:
        arguments = ['--model-dir', str(model_dir), '--mk-dir', str(mk_dir),
                     '--position', str(position), '--seed', str(seed)]
        profile.capture(Path(__file__), arguments, warmup)
        return

    import torch
    from megakernels.dispatch import (
        make_mk_interpreter,
        make_pyvm_interpreter,
        make_schedule_builder,
    )
    from megakernels.llama import LlamaForCausalLM
    from megakernels.model_types import ExtraModelConfig
    from megakernels.scheduler import assign_to_sms, tensorize_instructions

    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) != (9, 0, 132):
        raise ValueError('The upstream H100 latency build schedules one CTA on each of 132 SMs')
    torch.manual_seed(seed)
    config = ExtraModelConfig(interleave_rope=True, max_len_override=16384, max_batch_size=1)
    model = LlamaForCausalLM.from_pretrained(str(model_dir.resolve(strict=True)), device='cuda:0', extra_config=config)
    cfg = model.config
    shape = (cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads,
             cfg.num_key_value_heads, cfg.head_dim, cfg.vocab_size)
    if shape != (16, 2048, 8192, 32, 8, 64, 128256):
        raise ValueError('The compiled low-latency kernel requires the BF16 Llama 3.2 1B weight layout')

    if model.dtype != torch.bfloat16 or any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError('The low-latency kernel requires BF16 weights')

    # The reference and CUDA interpreter share weights and the schedule. Mutable state is private.
    builder = make_schedule_builder('latency')
    schedule = builder.build(model)
    other = builder.with_new_globals(schedule, model)
    reference, actual = schedule.globs, other.globs
    queues = assign_to_sms('rr', schedule=schedule)
    tensorize_instructions(actual, queues)
    reference.pos_id = actual.pos_id = position
    reference.hidden_states.normal_()
    hidden = reference.hidden_states.clone()
    reference.k_cache.normal_()
    reference.v_cache.normal_()
    actual.k_cache = reference.k_cache.clone()
    actual.v_cache = reference.v_cache.clone()
    key = actual.k_cache[:, :, position].clone()
    value = actual.v_cache[:, :, position].clone()
    make_pyvm_interpreter('latency').interpret(reference, schedule.get_linear_instructions())
    mk_dir = mk_dir.resolve(strict=True)
    interpreter = make_mk_interpreter('latency', mk_dir)
    # Upstream appends mk_dir to sys.path, so another build can shadow the requested one.
    import mk_llama
    if Path(mk_llama.__file__).resolve().parent != mk_dir:
        raise ValueError(f'Expected mk_llama from {mk_dir}, loaded {mk_llama.__file__}')
    for _ in range(warmup + 1):
        actual.hidden_states.copy_(hidden)
        actual.k_cache[:, :, position].copy_(key)
        actual.v_cache[:, :, position].copy_(value)
        actual.barriers.zero_()
        actual.logits.fill_(float('nan'))
        interpreter.interpret(actual)
        torch.cuda.synchronize()
        for before, after in ((reference.k_cache, actual.k_cache), (reference.v_cache, actual.v_cache)):
            if (not torch.equal(before[:, :, :position], after[:, :, :position])
                    or not torch.equal(before[:, :, position + 1:], after[:, :, position + 1:])):
                raise ValueError('Megakernel modified the KV cache outside the requested position')

    checks = {
        'hidden_states': compare_tensor('hidden_states', reference.hidden_states, actual.hidden_states),
        'logits': compare_tensor('logits', reference.logits, actual.logits),
        'k_append': compare_tensor('k_append', reference.k_cache[:, :, position], actual.k_cache[:, :, position]),
        'v_append': compare_tensor('v_append', reference.v_cache[:, :, position], actual.v_cache[:, :, position]),
    }
    print(json.dumps({'pos_id': position, 'seed': seed, 'calls': warmup + 1, 'checks': checks}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='Local Llama-3.2-1B safetensors')
    parser.add_argument('--mk-dir', type=Path, required=True, help='Directory containing the built mk_llama extension')
    parser.add_argument('--position', type=int, default=19)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=1)
    args, profile = parse_profile_options(parser, DEFAULT_PROFILE)
    run_decode(args.model_dir, args.mk_dir, args.position, args.seed, args.warmup,
               use_profiler=args.use_profiler, profile=profile)


if __name__ == '__main__':
    main()
