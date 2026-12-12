#!/usr/bin/env python
"""The fused AdamWBF16 launch: its host tables, and its kernel against the per-parameter one. In a fresh process,
since ``TRITON_INTERPRET`` is read at kernel definition."""

import collections
import math
import re
import types
import weakref

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature, native_specialize_impl

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ADAM_MAX_REGISTERS,
    _ADAM_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _MULTI_TENSOR_LAUNCH_CAPABILITIES,
    _ROLE_ROWS,
    _ROW_FIRST_PROGRAM,
    _ROW_NUMEL,
    _ROW_SEED,
    _SR_KEY,
    AdamWBF16,
    _adam_bf16_sr_kernel,
    _can_fuse_fp32,
    _divisibility,
    _fused_update,
    _FusedUpdate,
    _launch_fused,
    _launch_tables,
    _specialization,
    _tensors_per_launch,
    adamw_bf16_optimizer_from_args,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE, sr_param_index, sr_seed_pair
from tests.common.adamw_bf16_reference import _per_parameter_kernel
from tests.common.repo import probe_findings

_HPARAMS = (0.9, 0.999, 1.0 / 3.0, 0.1, 1e-8, 1.0 - 1e-3, 1.0 - 0.9, 1.0 - 0.999)
_MARKER = "FUSED_ADAMW_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import fused_kernel_mismatches
findings = fused_kernel_mismatches("cpu")
if not fused_kernel_mismatches("cpu", seed_shift=1):
    findings.append("a shifted seed changed no output: the comparison is blind to the rounding noise")
print({_MARKER!r} + "|".join(findings))
"""
_LOOKUP_MARKER = "ADAMW_LOOKUP_MISMATCHES:"
_LOOKUP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import lookup_mismatches
print({_LOOKUP_MARKER!r} + "|".join(lookup_mismatches()))
"""
_FIRST_STEP_MARKER = "ADAMW_FIRST_STEP_MISMATCHES:"
_CANCELLATION_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import first_step_cancellation_mismatches
print({_FIRST_STEP_MARKER!r} + "|".join(first_step_cancellation_mismatches()))
"""
_FP32_MARKER = "FUSED_FP32_MISMATCHES:"
_FP32_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import fp32_fused_mismatches
print({_FP32_MARKER!r} + "|".join(fp32_fused_mismatches("cpu")))
"""
_FUSED_VS_EAGER_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import first_step_eager_mismatches
print({_FIRST_STEP_MARKER!r} + "|".join(first_step_eager_mismatches()))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
# Hopper, the two Blackwell capabilities the multi-tensor launch is gated to, and two Blackwell ones outside it.
_CAPABILITIES = ((9, 0), (10, 0), (10, 3), (11, 0), (12, 0))
_LAYOUT_DEF = re.compile(r"^(#\w+) = (#ttg\.\w+<.*>)$", re.M)
_TENSOR_OP = re.compile(r"^\s*(?:(%[\w.]+) = )?(\w+\.\w+)\b(.*)$")
_SSA_NAME = re.compile(r"%[\w.]+")
_ATTRIBUTES = re.compile(r"\{[^{}]*\}")
_LAYOUT_NAME = re.compile(r"#\w+")
# ``%a:2 = ``, ``%a, %b = ``, which _TENSOR_OP does not take apart.
_MULTI_RESULT = re.compile(r"^\s*%[\w.]+(?::\d+|, %)")
_GLOBAL_ACCESS = re.compile(r"^\s+(?:@%p\d+\s+)?((?:ld|st)\.global[\w.]*)", re.M)
_FLOAT_OP = re.compile(r"^\s*(?:@%p\d+\s+)?((?:fma|mul|add|sub|div|sqrt|rcp|cvt|max|min|neg|abs|mad)\.[\w.]+)\s", re.M)
_TABLE_LOADS = ("ld.global.b64", "ld.global.v2.b64", "ld.global.v4.b64", "ld.global.b32")
_SKIP_FLAG_LOAD = "ld.global.b8"
# (grad dtype, grad scale, _FusedUpdate.divisible, skip flag): what step() meets, two other partial alignments, and none.
_SPECIALIZATIONS = (
    ("bf16", False, (True, True, True, True, True), True),
    ("bf16", True, (False, True, True, True, True), False),
    ("bf16", False, (True, True, False, True, True), True),
    ("bf16", True, (False, False, False, True, True), False),
    ("bf16", True, (True, False, False, True, True), True),
    ("fp32", True, (False, True, False, True, True), False),
    ("bf16", True, (True, False, False, True, False), True),
    ("bf16", False, (True, False, True, False, False), False),
    ("bf16", True, (False, False, False, False, False), True),
)
# sm103 compiles the multi-tensor launch of sm100 under another target string, so one cell builds it there.
_COMPILED_CELLS = [
    (*specialization, target)
    for specialization in _SPECIALIZATIONS
    for target in _TARGETS
    if target.arch != 103 or specialization == _SPECIALIZATIONS[0]
]


def _update(
    p: torch.Tensor, seed: int, *, grad: torch.Tensor | None = None, hparams: tuple = _HPARAMS
) -> _FusedUpdate:
    grad = torch.zeros_like(p) if grad is None else grad
    tensors = (p, grad, torch.zeros_like(p), torch.zeros_like(p))
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture
def capability(monkeypatch):
    _tensors_per_launch.cache_clear()
    yield lambda major_minor: monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    _tensors_per_launch.cache_clear()


def _compiled_asm(
    kernel, target: GPUTarget, signature: dict, constexprs: dict, divisible: tuple[str, ...], **options
) -> dict:
    """Marked 16-divisible, as Triton's launch specialization marks a 16-byte-aligned pointer or a multiple-of-16
    integer."""
    names = kernel.arg_names
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    asm = triton.compile(source, target=target, options={"num_warps": _ADAM_NUM_WARPS, **options}).asm
    # With a GPU visible, a compile that drops the target builds for that GPU instead of raising.
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    return asm


def _store_dataflow(ttgir: str, interned: dict) -> list[int]:
    """Each store as a graph of tensor ops with layouts resolved, since FMA association can differ between
    registers. Hash-consed: same ids compute every element alike."""
    layouts = dict(_LAYOUT_DEF.findall(ttgir))
    defs, stores = {}, []
    for line in ttgir.splitlines():
        match = _TENSOR_OP.match(line)
        if not match:
            assert not (_MULTI_RESULT.match(line) and "tensor<" in line), f"unparsed tensor op: {line.strip()}"
            continue
        result, op, rest = match.groups()
        rest = rest.split(" loc(")[0]
        operands, _, types = _ATTRIBUTES.sub("", rest).partition(" : ")
        if "tensor<" not in types:
            continue
        node = (
            op,
            _SSA_NAME.sub("%", operands).strip() + "".join(_ATTRIBUTES.findall(rest)),
            _LAYOUT_NAME.sub(lambda name: layouts.get(name.group(0), name.group(0)), types),
            tuple(_SSA_NAME.findall(operands)),
        )
        if result:
            defs[result] = node
        if op == "tt.store":
            stores.append(node)

    ids: dict[str, int] = {}

    def intern(node: tuple) -> int:
        op, attributes, types, operands = node
        key = (op, attributes, types, tuple(value_id(name) for name in operands))
        return interned.setdefault(key, len(interned))

    def value_id(name: str) -> int:
        if name not in defs:
            return interned.setdefault(("scalar",), len(interned))
        if name not in ids:
            ids[name] = intern(defs[name])
        return ids[name]

    return [intern(store) for store in stores]


def _launcher_marks_divisible(arg) -> bool:
    return native_specialize_impl(BaseBackend, arg, False, True, True)[1] == "D"


def test_tables_address_every_tensor_and_count_its_programs():
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    shared = torch.zeros(2 * per_program + 5000, dtype=torch.bfloat16)
    params = [
        shared[2000:3025],
        torch.zeros(1, dtype=torch.bfloat16),
        shared[7:2106],
        shared[4500 : 4500 + per_program + 1],
        shared[4500 + per_program + 3 : 4500 + 2 * per_program + 3],
    ]
    updates = [_update(p, seed) for p, seed in zip(params, (11, 22, 33, 44, 55), strict=True)]

    index, hparams, num_programs = _launch_tables(updates)
    rows = index.tolist()

    programs = [1, 1, 1, 2, 1]
    assert [triton.cdiv(triton.cdiv(p.numel(), SR_BLOCK_SIZE), _BLOCKS_PER_PROGRAM) for p in params] == programs
    assert num_programs == sum(programs)
    assert rows[_ROW_FIRST_PROGRAM] == [sum(programs[:i]) for i in range(len(programs))]
    assert rows[_ROW_NUMEL] == [p.numel() for p in params]
    assert rows[_ROW_SEED] == [11, 22, 33, 44, 55]
    for row, role in zip(_ROLE_ROWS, range(4), strict=True):
        base = updates[0].tensors[role]
        for update, offset in zip(updates, rows[row], strict=True):
            tensor = update.tensors[role]
            assert base.data_ptr() + offset * tensor.element_size() == tensor.data_ptr()
    assert rows[_ROLE_ROWS[0]][2] < 0, "the third param sits before the base: a negative offset"
    expected = torch.tensor([[torch.tensor(h, dtype=torch.float32).item()] * len(updates) for h in _HPARAMS])
    assert hparams.dtype == torch.float32 and torch.equal(hparams, expected)


def test_tables_keep_per_tensor_scalars_and_seeds():
    """Params at different steps (a resumed run) share a launch."""
    first = _update(torch.zeros(4, dtype=torch.bfloat16), 5, hparams=(0.9, 0.999, 0.5, 0.25, 1e-8, 1.0, 0.1, 0.001))
    second = _update(torch.zeros(4, dtype=torch.bfloat16), 6, hparams=(0.8, 0.99, 0.125, 0.75, 1e-6, 0.9, 0.2, 0.01))

    index, hparams, _ = _launch_tables([first, second])

    assert index.tolist()[_ROW_SEED] == [5, 6]
    assert torch.equal(hparams[:, 0], torch.tensor(first.hparams, dtype=torch.float32))
    assert torch.equal(hparams[:, 1], torch.tensor(second.hparams, dtype=torch.float32))


@pytest.mark.parametrize(
    "grad",
    [
        torch.zeros(8, 4, dtype=torch.bfloat16).t(),  # Strided: the kernel indexes flat storage.
        torch.zeros(64, dtype=torch.bfloat16)[::2],  # Viewable as 1-D, yet not contiguous.
        torch.zeros(31, dtype=torch.bfloat16),
    ],
)
def test_tables_refuse_tensors_the_kernel_would_misread(grad):
    p = torch.zeros(4, 8, dtype=torch.bfloat16)
    good = _update(torch.zeros(3, dtype=torch.bfloat16), 1)
    with pytest.raises(ValueError, match="contiguous, element-aligned local shards"):
        _launch_tables([good, _update(p, 2, grad=grad)])


@pytest.mark.parametrize("table_size", [2, 3], ids=["smaller", "not_a_power_of_two"])
def test_launch_refuses_a_table_its_lookup_cannot_cover(table_size):
    """The lookup halves a power-of-two table to one slot, so a tensor past it would resolve to another tensor's
    slot."""
    updates = [_update(torch.zeros(4, dtype=torch.bfloat16), seed) for seed in range(3)]
    index, hparams, num_programs = _launch_tables(updates)
    with pytest.raises(ValueError, match=f"got a table of {table_size} for 3 tensors"):
        _launch_fused(updates, index, hparams, num_programs, None, None, table_size)


def test_group_key_separates_what_one_launch_cannot_mix():
    p = torch.zeros(4, dtype=torch.bfloat16)
    assert _update(p, 1).group_key == _update(torch.zeros(9, dtype=torch.bfloat16), 2).group_key
    assert _update(p, 1).group_key != _update(p, 1, grad=torch.zeros(4)).group_key
    aligned = _update(torch.zeros(32, dtype=torch.bfloat16), 1)
    assert all(aligned.divisible) and aligned.group_key != _update(p, 1).group_key
    buffer = torch.zeros(64, dtype=torch.bfloat16)
    shifted_grad = _update(torch.zeros(32, dtype=torch.bfloat16), 1, grad=buffer.narrow(0, 4, 32))
    assert shifted_grad.group_key != aligned.group_key, "one role's alignment alone keys a launch apart"


def test_divisibility_is_each_tensors_launch_specialization():
    bf16 = torch.zeros(4096, dtype=torch.bfloat16)
    fp32 = torch.zeros(4096)
    updates = [
        _update(bf16.narrow(0, 64, 1024), 1),
        _update(bf16.narrow(0, 64, 1032), 1),
        _update(bf16.narrow(0, 68, 1024), 1),
        _update(bf16.narrow(0, 64, 1024), 1, grad=bf16.narrow(0, 2049, 1024)),
        _update(bf16.narrow(0, 64, 1024), 1, grad=fp32.narrow(0, 4, 1024)),
        _update(bf16.narrow(0, 64, 1024), 1, grad=fp32.narrow(0, 2, 1024)),
        _update(bf16.narrow(0, 65, 1), 1),
    ]
    for update in updates:
        launcher = (update.tensors[0].numel(), *update.tensors)
        assert update.divisible == tuple(map(_launcher_marks_divisible, launcher)), update.divisible
    assert [update.divisible for update in updates] == [
        (True, True, True, True, True),
        (False, True, True, True, True),
        (True, False, True, True, True),
        (True, True, False, True, True),
        (True, True, True, True, True),
        (True, True, False, True, True),
        (False, False, True, True, True),
    ]
    p = torch.zeros(16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one specialization"):
        _specialization((_update(p, 1).divisible, _update(p, 1, grad=bf16.narrow(0, 1, 16)).divisible))


def test_fused_update_carries_its_param_step_scalars_and_seed():
    params = {f"w{i}": nn.Parameter(torch.zeros(32, dtype=torch.bfloat16)) for i in range(4)}
    groups = [
        {"params": [params["w0"], params["w1"]], "param_names": ["w0", "w1"], "weight_decay": 0.1},
        {
            "params": [params["w2"], params["w3"]],
            "param_names": ["w2", "w3"],
            "weight_decay": 0.0,
            "lr": 3e-3,
            "betas": (0.8, 0.95),
            "eps": 1e-6,
        },
    ]
    optimizer = AdamWBF16(groups, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    steps = {"w0": 1, "w1": 7, "w2": 2, "w3": 40}
    checked = 0
    for group in optimizer.param_groups:
        beta1, beta2 = group["betas"]
        lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
        for p, name in zip(group["params"], group["param_names"], strict=True):
            p.grad = torch.zeros_like(p)
            state = {"step": steps[name], "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
            update = _fused_update(p, name, state, group)
            step = steps[name]
            assert update.param is p
            assert [t.data_ptr() for t in update.tensors] == [
                t.data_ptr() for t in (p, p.grad, state["exp_avg"], state["exp_avg_sq"])
            ]
            assert update.hparams == (
                beta1,
                beta2,
                lr / (1.0 - beta1**step),
                math.sqrt(1.0 - beta2**step),
                eps,
                1.0 - lr * wd,
                1.0 - beta1,
                1.0 - beta2,
            ), name
            assert update.seed == sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0], name
            checked += 1
    assert checked == 4


@pytest.mark.parametrize("major_minor", _CAPABILITIES, ids=lambda c: f"sm{c[0]}{c[1]}")
def test_only_sm100_and_sm103_launch_many_tensors_at_once(capability, major_minor):
    capability(major_minor)
    expected = _MAX_TENSORS_PER_LAUNCH if major_minor in {(10, 0), (10, 3)} else 1
    assert _tensors_per_launch(torch.device("cuda", 0)) == expected


@pytest.mark.parametrize(
    ("parameter", "major_minor", "named_step"),
    [
        (_CudaParameter, (10, 3), f"(fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)"),
        (_CudaParameter, (9, 0), "(fused Triton step, up to 1 per launch)"),
        (nn.Parameter, (10, 3), "(eager step)"),
    ],
    ids=["sm103", "sm90", "off_cuda"],
)
def test_the_build_line_names_the_step_the_params_take(capability, caplog, parameter, major_minor, named_step):
    """The launch width moves step time between GPUs."""
    capability(major_minor)
    model = nn.Module()
    model.weight = parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with caplog.at_level("INFO", logger=adamw_bf16.logger.name):
        adamw_bf16_optimizer_from_args(model, args, ["weight"])
    (line,) = [record.getMessage() for record in caplog.records if "AdamWBF16 optimizer" in record.getMessage()]
    assert named_step in line, line


@pytest.mark.parametrize("major_minor", [(10, 0), (9, 0)], ids=["sm100", "sm90"])
def test_step_launches_full_chunks_from_each_steps_tensors(monkeypatch, capability, major_minor):
    """Grads reallocated between steps (an FSDP2 reshard) are addressed where they now live."""
    capability(major_minor)
    # One tensor per launch on SM90; small-tensor hybrid batching and cached tables would alter uncached launches.
    monkeypatch.setenv("HALO_ADAMW_HYBRID_BATCH", "0")
    monkeypatch.setenv("HALO_ADAMW_CACHE_TABLES", "0")
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, _, __, scale, ___, table_size, **____: launches.append(
            (updates[:], index, scale, table_size)
        ),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    # Two full launches of the aligned key go out mid-step and leave it empty; the odd-sized key ends partial.
    sizes = [32] * 250 + [33] * 5 + [0] + [32] * 262 + [33] * 5
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)

    for step in (1, 2):
        # Allocated while the previous grads still live, so every grad moves.
        grads = [torch.randn(n).bfloat16() for n in sizes]
        moved = [
            p.grad is None or p.grad.data_ptr() != g.data_ptr()
            for p, g in zip(params, grads, strict=True)
            if g.numel()
        ]
        assert all(moved), "a grad kept its storage, so a stale table would go unseen"
        for p, grad in zip(params, grads, strict=True):
            p.grad = grad
        versions = [p._version for p in params]
        scale = torch.tensor(0.5) if step == 2 else None
        if scale is not None:
            optimizer.defer_grad_scale(scale)
        launches.clear()
        optimizer.step()

        aligned = [id(p) for p, n in zip(params, sizes, strict=True) if n == 32]
        odd = [id(p) for p, n in zip(params, sizes, strict=True) if n == 33]
        if major_minor == (10, 0):
            cap = _MAX_TENSORS_PER_LAUNCH
            expected = [aligned[:cap], aligned[cap : 2 * cap], odd]
        else:
            expected = [[id(p)] for p, n in zip(params, sizes, strict=True) if n]
        assert [[id(update.param) for update in updates] for updates, _, _, _ in launches] == expected, step
        width = _MAX_TENSORS_PER_LAUNCH if major_minor == (10, 0) else 1
        assert {table_size for *_, table_size in launches} == {width}, "every launch searches the device's full table"
        assert all(
            launched is None if scale is None else torch.equal(launched, scale) for _, _, launched, _ in launches
        ), "every launch, the ones sent mid-step included, takes the step's deferred scale"
        assert [p._version for p in params] == [v + 1 for v in versions], "every fused param's version moves"
        for updates, index, _, _ in launches:
            rows = index.tolist()
            assert rows[_ROW_SEED] == [update.seed for update in updates]
            for row, role in zip(_ROLE_ROWS, range(4), strict=True):
                base = updates[0].tensors[role]
                for update, offset in zip(updates, rows[row], strict=True):
                    tensor = update.tensors[role]
                    assert base.data_ptr() + offset * tensor.element_size() == tensor.data_ptr()
            assert [update.tensors[1].data_ptr() for update in updates] == [
                update.param.grad.data_ptr() for update in updates
            ]


@pytest.mark.parametrize("deferred", [False, True], ids=["plain", "clip_and_guard"])
def test_a_changing_set_of_gradients_compiles_one_variant_per_specialization(monkeypatch, capability, deferred):
    """An EP rank whose local experts get no tokens holds no gradient, so the count moves per step. Run on sm_103;
    elsewhere every launch steps one tensor."""
    capability((10, 3))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    kernel = adamw_bf16._adam_bf16_sr_kernel
    bind = create_function_from_signature(kernel.signature, kernel.params, BaseBackend)
    count_arg = kernel.arg_names.index("num_tensors")
    launches: list[tuple[int, int, tuple]] = []
    step = 0

    class _Launcher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                _, specialization, options = bind(*args, **kwargs)
                launches.append((step, args[count_arg], (tuple(specialization), tuple(sorted(options.items())))))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _Launcher())
    sizes = [32] * 300 + [33] * 5
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    # The 32-element key steps 300, 272, 257, 300 and 200 tensors, the 33-element key 5, 5, 5, 1 and 2.
    with_grads = [range(305), range(28, 305), range(43, 305), range(301), [*range(100, 300), 303, 304]]
    for step, indices in enumerate(with_grads, start=1):
        for p in params:
            p.grad = None
        for i in indices:
            params[i].grad = torch.ones_like(params[i])
        if deferred:
            optimizer.defer_grad_scale(torch.tensor(0.5))
            optimizer.skip_next_step_if(torch.tensor(False))
        optimizer.step()
        if deferred:
            optimizer.settle_step(False)

    counts = [sorted(n for at, n, _ in launches if at == s) for s in range(1, len(with_grads) + 1)]
    assert len({tuple(c) for c in counts}) == len(with_grads), f"the launches did not change between steps: {counts}"
    first = {key for at, _, key in launches if at == 1}
    later = {key for at, _, key in launches if at > 1} - first
    assert len(first) == 2 and not later, (
        f"{len(first)} variants for the step's 2 specializations, and later steps key {len(later)} more"
    )


@pytest.mark.parametrize(
    ("grad_dtype", "has_scale", "divisible", "has_skip", "target"),
    _COMPILED_CELLS,
    ids=[
        f"{g}-{'scale' if s else 'no_scale'}-{''.join(str(int(f)) for f in d)}-{'skip' if k else 'no_skip'}-sm{t.arch}"
        for g, s, d, k, t in _COMPILED_CELLS
    ],
)
def test_compiled_kernel_matches_a_lone_tensor_launch(grad_dtype, has_scale, divisible, has_skip, target):
    """The PTX schedule may place ops around the table loads and block loop; the skip flag adds its one read and
    changes nothing else."""
    scale_ptr = "*fp32" if has_scale else f"*{grad_dtype}"
    oracle_signature = {
        "p_ptr": "*bf16",
        "grad_ptr": f"*{grad_dtype}",
        **dict.fromkeys(("ea_ptr", "easq_ptr"), "*bf16"),
        **dict.fromkeys(
            ("beta1", "beta2", "step_size", "bc2_sqrt", "eps", "wd_factor", "one_minus_beta1", "one_minus_beta2"),
            "fp32",
        ),
        "n_elements": "i32",
        "seed": "i32",
        "grad_scale_ptr": scale_ptr,
        "HAS_GRAD_SCALE": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    roles = [name for name, flag in zip(("p", "grad", "ea", "easq"), divisible[1:], strict=True) if flag]
    oracle = _compiled_asm(
        _per_parameter_kernel,
        target,
        oracle_signature,
        {"HAS_GRAD_SCALE": has_scale, "BLOCK_SIZE": SR_BLOCK_SIZE},
        (*(f"{role}_ptr" for role in roles), "grad_scale_ptr", *(("n_elements",) if divisible[0] else ())),
    )
    specialization = _specialization([divisible])
    fused_signature = {
        "p_base": "*bf16",
        "grad_base": f"*{grad_dtype}",
        **dict.fromkeys(("ea_base", "easq_base"), "*bf16"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": scale_ptr,
        "skip_ptr": "*i1",
        **dict.fromkeys(
            (
                "HAS_GRAD_SCALE",
                "HAS_SKIP",
                *specialization,
                "BF16_MASTER",
                "UNMASKED_INTERIOR",
                "TABLE_SIZE",
                "BLOCKS_PER_PROGRAM",
                "BLOCK_SIZE",
            ),
            "constexpr",
        ),
    }
    # The launcher marks each base by the launch's first tensor of that role, which shares the role's flag.
    fused = _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        fused_signature,
        {
            "HAS_GRAD_SCALE": has_scale,
            "HAS_SKIP": has_skip,
            "BF16_MASTER": True,
            "UNMASKED_INTERIOR": False,
            "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH
            if divmod(target.arch, 10) in _MULTI_TENSOR_LAUNCH_CAPABILITIES
            else 1,
            "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            **specialization,
        },
        (*(f"{role}_base" for role in roles), "index_table", "hparam_table", "grad_scale_ptr"),
        maxnreg=_ADAM_MAX_REGISTERS,
    )

    def data_accesses(ptx: str) -> collections.Counter:
        return collections.Counter(
            op for op in _GLOBAL_ACCESS.findall(ptx) if op not in _TABLE_LOADS and op != _SKIP_FLAG_LOAD
        )

    def float_ops(ptx: str) -> collections.Counter:
        return collections.Counter(op for op in _FLOAT_OP.findall(ptx) if ".f32" in op or ".bf16" in op)

    expected = data_accesses(oracle["ptx"])
    vectorized = divisible[0] and any(divisible[1:])
    assert any(".v" in op for op in expected) == vectorized, f"the oracle's specialization did not hold: {expected}"
    interned: dict = {}
    assert _store_dataflow(fused["ttgir"], interned) == _store_dataflow(oracle["ttgir"], interned)
    assert data_accesses(fused["ptx"]) == expected
    assert float_ops(fused["ptx"]) == float_ops(oracle["ptx"])
    assert _GLOBAL_ACCESS.findall(fused["ptx"]).count(_SKIP_FLAG_LOAD) == int(has_skip)


@pytest.mark.parametrize("target", _TARGETS[:2], ids=lambda t: f"sm{t.arch}")
def test_compiled_fp32_kernel_rounds_each_eager_op_apart(target):
    """Only the three multiply-adds the eager step fuses run as FMAs, and sqrt and division round exactly: contracted,
    the same launch fuses more."""
    specialization = _specialization([(True, True, True, True, True)])
    signature = {
        **dict.fromkeys(("p_base", "grad_base", "ea_base", "easq_base"), "*fp32"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32",
        "skip_ptr": "*i1",
        **dict.fromkeys(
            (
                "HAS_GRAD_SCALE",
                "HAS_SKIP",
                *specialization,
                "BF16_MASTER",
                "UNMASKED_INTERIOR",
                "TABLE_SIZE",
                "BLOCKS_PER_PROGRAM",
                "BLOCK_SIZE",
            ),
            "constexpr",
        ),
    }
    constexprs = {
        "HAS_GRAD_SCALE": True,
        "HAS_SKIP": True,
        "BF16_MASTER": False,
        "UNMASKED_INTERIOR": False,
        "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH,
        "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
        **specialization,
    }
    divisible = ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table", "grad_scale_ptr")

    def fmas(fusion: bool) -> collections.Counter:
        ptx = _compiled_asm(
            _adam_bf16_sr_kernel,
            target,
            signature,
            constexprs,
            divisible,
            maxnreg=_ADAM_MAX_REGISTERS,
            enable_fp_fusion=fusion,
        )["ptx"]
        return collections.Counter(op for op in _FLOAT_OP.findall(ptx) if op.endswith(".f32"))

    per_thread = SR_BLOCK_SIZE // (_ADAM_NUM_WARPS * 32)
    unfused, contracted = fmas(False), fmas(True)
    assert unfused["fma.rn.f32"] == 3 * per_thread, unfused
    assert unfused["sqrt.rn.f32"] == per_thread and unfused["div.rn.f32"] >= per_thread, unfused
    assert contracted["fma.rn.f32"] > unfused["fma.rn.f32"], "the probe cannot see contraction"


def test_fp32_params_take_their_own_fused_launch(monkeypatch, capability):
    """fp32 params (fp32_experts, fp32_non_ep_params) leave the eager per-tensor step for one launch per
    specialization, uncontracted, beside the bf16 launch."""
    capability((10, 0))
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, *_, **__: launches.append([update.tensors[0].dtype for update in updates]),
    )
    monkeypatch.setattr(
        adamw_bf16, "_eager_adam_fp32_step", lambda *_, **__: pytest.fail("an fp32 CUDA param took the eager step")
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    dtypes = [torch.float32, torch.bfloat16] * 3
    params = [_CudaParameter(torch.zeros(32, dtype=dtype)) for dtype in dtypes]
    for p in params:
        p.grad = torch.ones_like(p)
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    versions = [p._version for p in params]
    optimizer.step()
    assert sorted(launches, key=str) == [[torch.bfloat16] * 3, [torch.float32] * 3]
    assert [p._version for p in params] == [v + 1 for v in versions], "every fused param's version moves"


@pytest.mark.parametrize("case", ["noncontiguous", "tensor_lr", "index_bound"])
def test_fp32_fused_eligibility_preserves_eager_cases(case):
    """The flat launch declines layouts, scalar types and sizes that the eager update accepts."""
    group = {"lr": 1e-2, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
    if case == "noncontiguous":
        param = _CudaParameter(torch.zeros(4, 8, dtype=torch.float32).t())
        param.grad = torch.ones_like(param)
        state = {"step": 1, "exp_avg": torch.zeros_like(param), "exp_avg_sq": torch.zeros_like(param)}
    elif case == "tensor_lr":
        param = _CudaParameter(torch.zeros(32, dtype=torch.float32))
        param.grad = torch.ones_like(param)
        state = {"step": 1, "exp_avg": torch.zeros_like(param), "exp_avg_sq": torch.zeros_like(param)}
        group["lr"] = torch.tensor(1e-2)
    else:

        class _HugeTensor:
            dtype = torch.float32

            def __init__(self):
                self.grad = self

            def numel(self):
                return 2**31

            def is_contiguous(self):
                return True

        huge = _HugeTensor()
        param = huge
        state = {"step": 1, "exp_avg": huge, "exp_avg_sq": huge}

    assert not _can_fuse_fp32(param, state, group)


@pytest.mark.parametrize("case", ["noncontiguous", "tensor_lr"], ids=["strided", "tensor_lr"])
def test_fp32_cuda_fallback_runs_the_eager_update(monkeypatch, case):
    """Unsupported FP32 layouts and tensor learning rates must not enter the flat launch."""
    if case == "noncontiguous":
        param = _CudaParameter(torch.zeros(4, 8, dtype=torch.float32).t())
        lr = 1e-2
    else:
        param = _CudaParameter(torch.zeros(32, dtype=torch.float32))
        lr = torch.tensor(1e-2)
    param.grad = torch.ones_like(param)
    monkeypatch.setattr(adamw_bf16, "_launch_fused", lambda *_: pytest.fail("ineligible FP32 update was fused"))
    optimizer = AdamWBF16([("w", param)], lr=lr)
    optimizer.step()


def test_fused_fp32_kernel_matches_lone_launches_and_the_eager_step_interpreted():
    assert probe_findings(_FP32_PROBE, _FP32_MARKER) == []


def test_lookup_matches_the_block_scan_interpreted():
    assert probe_findings(_LOOKUP_PROBE, _LOOKUP_MARKER) == []


def test_fused_kernel_matches_per_parameter_kernel_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_fused_first_step_lands_where_float64_adamw_does_interpreted():
    """At beta2 0.999 and 0.9999: ``p = -lr`` under a negative gradient lands on 0 after step 1."""
    assert probe_findings(_CANCELLATION_PROBE, _FIRST_STEP_MARKER) == []


def test_fused_first_step_matches_the_eager_step_interpreted():
    """At beta2 0.99999, against the eager step, which takes 1 - beta from the float64 betas."""
    assert probe_findings(_FUSED_VS_EAGER_PROBE, _FIRST_STEP_MARKER) == []


@pytest.mark.parametrize(
    ("major_minor", "expected"),
    [((9, 0), 48), ((10, 0), 40), ((10, 3), 40), ((12, 0), 64), ((12, 1), 64), ((8, 0), 48)],
    ids=lambda c: f"sm{c[0]}{c[1]}" if isinstance(c, tuple) else f"reg{c}",
)
def test_adam_max_registers_defaults_and_override(monkeypatch, caplog, capability, major_minor, expected):
    capability(major_minor)
    monkeypatch.delenv("HALO_ADAMW_MAX_REGISTERS", raising=False)
    dev = torch.device("cuda", 0)
    assert adamw_bf16._adam_max_registers(dev) == expected

    monkeypatch.setenv("HALO_ADAMW_MAX_REGISTERS", "32")
    assert adamw_bf16._adam_max_registers(dev) == 32
    monkeypatch.setenv("HALO_ADAMW_MAX_REGISTERS", "48")
    assert adamw_bf16._adam_max_registers(dev) == 48
    monkeypatch.setenv("HALO_ADAMW_MAX_REGISTERS", "0")
    assert adamw_bf16._adam_max_registers(dev) is None
    adamw_bf16._warned_invalid_max_registers.clear()
    monkeypatch.setenv("HALO_ADAMW_MAX_REGISTERS", "-4")
    with caplog.at_level("WARNING", logger=adamw_bf16.logger.name):
        assert adamw_bf16._adam_max_registers(dev) == expected
        assert adamw_bf16._adam_max_registers(dev) == expected
    assert sum("Ignoring HALO_ADAMW_MAX_REGISTERS=-4" in rec.message for rec in caplog.records) == 1


def test_cached_launch_tables_hit_on_steady_steps_and_match_uncached(monkeypatch, capability):
    """Steady steps reuse cached static tables even when grads reallocate and LR changes, matching uncached tables."""
    capability((10, 0))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    orig_tables = adamw_bf16._launch_tables
    table_calls = 0

    def counting_tables(updates):
        nonlocal table_calls
        table_calls += 1
        return orig_tables(updates)

    monkeypatch.setattr(adamw_bf16, "_launch_tables", counting_tables)
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused_kernel",
        lambda p, g, ea, easq, num_t, idx, hp, *_, **__: captured.append((idx.clone(), hp.clone())),
    )

    def _run_three_steps(cache_enabled: bool) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
        nonlocal table_calls
        table_calls = 0
        captured.clear()
        monkeypatch.setenv("HALO_ADAMW_CACHE_TABLES", "1" if cache_enabled else "0")
        params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in (32, 64, 33, 0)]
        opt = AdamWBF16(
            [
                {"params": params[:2], "param_names": ["w0", "w1"], "weight_decay": 0.1, "lr": 1e-2},
                {"params": params[2:], "param_names": ["w2", "w3"], "weight_decay": 0.0, "lr": 5e-3},
            ]
        )
        held_grads = []
        for step in (1, 2, 3):
            opt.param_groups[0]["lr"] = 1e-2 / step
            grads = [torch.ones(p.shape, dtype=torch.bfloat16) for p in params]
            held_grads.append(grads)  # Keep prior grads alive so every step reallocates grad pointers.
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            opt.step()
        return list(captured), table_calls

    cached_out, cached_calls = _run_three_steps(True)
    uncached_out, uncached_calls = _run_three_steps(False)
    # Step 1 builds (2 launches for 32/64 + 33) + builds cache (2 calls) = 4; steps 2 and 3 hit cache (0 calls).
    assert cached_calls == 4 and uncached_calls == 6
    assert len(cached_out) == len(uncached_out)
    for (ci, ch), (ui, uh) in zip(cached_out, uncached_out, strict=True):
        # Static rows (first_program, numel, seed) and hparams must match bit for bit.
        assert torch.equal(ci[:3], ui[:3])
        assert torch.equal(ch, uh)


def test_cached_launch_tables_invalidate_on_stale_state_or_pointers(monkeypatch, capability):
    """Every structural or storage change invalidates the cached table so stale pointers are never launched."""
    capability((10, 0))
    monkeypatch.setenv("HALO_ADAMW_CACHE_TABLES", "1")
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    launches: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], int, torch.Tensor]] = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused_kernel",
        lambda p, g, ea, easq, num_t, idx, *_, **__: launches.append(((p, g, ea, easq), num_t, idx.clone())),
    )

    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(3)]
    opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)

    def _step_and_check_ptrs(active_params=None):
        launches.clear()
        opt.step()
        expected_params = [p for p in (params if active_params is None else active_params) if p.grad is not None]
        seen = 0
        for bases, num_t, idx in launches:
            rows = idx.tolist()
            group_ps = expected_params[seen : seen + num_t]
            seen += num_t
            assert bases[0].data_ptr() == group_ps[0].data_ptr()
            assert bases[1].data_ptr() == group_ps[0].grad.data_ptr()
            for row, role in zip(_ROLE_ROWS, range(4), strict=True):
                base_ptr = bases[role].data_ptr()
                elem_size = bases[role].element_size()
                for p, off in zip(group_ps, rows[row], strict=True):
                    t = (p, p.grad, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])[role]
                    assert base_ptr + off * elem_size == t.data_ptr()
        assert seen == len(expected_params)

    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    assert opt._launch_cache is not None
    cache_obj = opt._launch_cache

    # 1. Steady step hits the same cache instance.
    _step_and_check_ptrs()
    assert opt._launch_cache is cache_obj

    # 2. Replacing param storage pointer invalidates and rebuilds with the new pointer.
    old_data = params[1].data
    params[1].data = torch.ones(32, dtype=torch.bfloat16)
    assert params[1].data_ptr() != old_data.data_ptr()
    _step_and_check_ptrs()
    assert opt._launch_cache is not cache_obj
    cache_obj = opt._launch_cache

    # 3. Shifting a grad off 16-byte alignment invalidates and splits launches.
    buf = torch.ones(64, dtype=torch.bfloat16)
    params[2].grad = buf.narrow(0, 1, 32)
    _step_and_check_ptrs()
    assert opt._launch_cache is not cache_obj and len(launches) == 2
    cache_obj = opt._launch_cache
    params[2].grad = torch.ones(32, dtype=torch.bfloat16)
    _step_and_check_ptrs()
    assert opt._launch_cache is not cache_obj and len(launches) == 1
    cache_obj = opt._launch_cache

    # 4. Dropping a grad to None invalidates and excludes that param.
    params[0].grad = None
    _step_and_check_ptrs()
    assert opt._launch_cache is not cache_obj and launches[0][1] == 2
    params[0].grad = torch.ones(32, dtype=torch.bfloat16)
    _step_and_check_ptrs()
    cache_obj = opt._launch_cache

    # 5. Replacing exp_avg storage (simulating checkpoint/state mutation) invalidates.
    old_ea = opt.state[params[0]]["exp_avg"]
    opt.state[params[0]]["exp_avg"] = torch.zeros_like(params[0])
    assert opt.state[params[0]]["exp_avg"].data_ptr() != old_ea.data_ptr()
    _step_and_check_ptrs()
    assert opt._launch_cache is not cache_obj
    cache_obj = opt._launch_cache

    # 6. Non-uniform step counts miss the cache and fall back cleanly.
    opt.state[params[1]]["step"] += 3
    _step_and_check_ptrs()
    assert opt._launch_cache is not cache_obj
    opt.state[params[1]]["step"] = opt.state[params[0]]["step"]
    _step_and_check_ptrs()
    cache_obj = opt._launch_cache

    # 7. load_state_dict invalidates immediately.
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    del sd
    assert opt._launch_cache is None
    _step_and_check_ptrs()
    assert opt._launch_cache is not None

    # 8. Cached step_skip rollback restores step counts and keeps no strong ref to optimizer state.
    steps_before = [opt.state[p]["step"] for p in params]
    opt.skip_next_step_if(torch.tensor(True))
    _step_and_check_ptrs()
    assert [opt.state[p]["step"] for p in params] == [s + 1 for s in steps_before]
    opt.settle_step(skipped=True)
    assert [opt.state[p]["step"] for p in params] == steps_before
    launches.clear()
    ea_ref = weakref.ref(opt.state[params[0]]["exp_avg"])
    opt.state.clear()
    assert ea_ref() is None, "launch cache kept optimizer state alive after state.clear()"

    # 9. add_param_group invalidates immediately.
    extra = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    extra.grad = torch.ones_like(extra)
    _step_and_check_ptrs()
    assert opt._launch_cache is not None
    opt.add_param_group({"params": [extra], "param_names": ["w_extra"], "lr": 1e-3})
    assert opt._launch_cache is None
    _step_and_check_ptrs(active_params=[*params, extra])
    assert sum(num_t for _, num_t, _ in launches) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
