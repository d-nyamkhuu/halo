"""CPU unit tests for ``halo.kernels.triton_fast_launch`` direct compiled-kernel caching and guards."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from halo.kernels import triton_fast_launch as tfl


class _FakeLauncher:
    def __init__(self):
        self.calls: list[tuple] = []

    def __call__(self, *args):
        self.calls.append(args)


class _FakeCompiledKernel:
    def __init__(self, launcher, sig_len: int):
        self.run = launcher
        self.function = 0xDEADBEEF
        self.packed_metadata = (4, 1, 0)
        self.src = SimpleNamespace(signature={f"a{i}": "i32" for i in range(sig_len)})
        self._module_pid = os.getpid()
        self.inited = False

    def _init_handles(self):
        self.inited = True


class _FakeParam:
    def __init__(self, *, is_constexpr: bool = False, do_not_specialize: bool = False, no_align: bool = False):
        self.is_constexpr = is_constexpr
        self.do_not_specialize = do_not_specialize
        self.do_not_specialize_on_alignment = no_align


class _FakeJitFn:
    def __init__(self, params, compiled):
        self.params = params
        self.pre_run_hooks = []
        self._compiled = compiled
        self.jit_calls: list[tuple] = []

    def __getitem__(self, grid):
        def _runner(*args, **kwargs):
            self.jit_calls.append((grid, args, kwargs))
            return self._compiled

        return _runner


def test_triton_fast_launch_caches_portable_compiled_run_and_honors_kill_switch(monkeypatch):
    tfl.clear_triton_fast_launch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    monkeypatch.setattr(tfl, "_current_stream_handle", lambda _dev: 777)

    launcher = _FakeLauncher()
    compiled = _FakeCompiledKernel(launcher, sig_len=3)
    params = [_FakeParam(no_align=True), _FakeParam(do_not_specialize=True), _FakeParam(is_constexpr=True)]
    jit = _FakeJitFn(params, compiled)

    t = torch.empty(16, dtype=torch.bfloat16)
    # Cold call compiles/launches via JITFunction and populates cache.
    tfl.launch_triton_fast(jit, (4,), ("k",), (t, 16, 64), device_index=0, kwargs={"enable_fp_fusion": False})
    assert len(jit.jit_calls) == 1
    assert len(launcher.calls) == 0
    assert compiled.inited is True

    # Hot call hits portable CompiledKernel.run without touching JITFunction.
    tfl.launch_triton_fast(jit, (8,), ("k",), (t, 32, 64), device_index=0, kwargs={"enable_fp_fusion": False})
    assert len(jit.jit_calls) == 1
    assert len(launcher.calls) == 1
    call = launcher.calls[0]
    assert call[0:6] == (8, 1, 1, 777, 0xDEADBEEF, (4, 1, 0))
    assert call[6:9] == (None, None, None)
    assert call[9:] == (t, 32, 64)

    # Kill-switch HALO_FAST_DISPATCH=0 bypasses direct launcher cleanly.
    monkeypatch.setenv("HALO_FAST_DISPATCH", "0")
    tfl.launch_triton_fast(jit, (8,), ("k",), (t, 32, 64), device_index=0)
    assert len(jit.jit_calls) == 2
    assert len(launcher.calls) == 1


def test_triton_fast_launch_guards_specialization_and_i32_range(monkeypatch):
    tfl.clear_triton_fast_launch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    monkeypatch.setattr(tfl, "_current_stream_handle", lambda _dev: 555)

    launcher = _FakeLauncher()
    compiled = _FakeCompiledKernel(launcher, sig_len=3)
    params = [_FakeParam(no_align=True), _FakeParam(do_not_specialize=False), _FakeParam(do_not_specialize=True)]
    jit = _FakeJitFn(params, compiled)

    t_bf16 = torch.empty(16, dtype=torch.bfloat16)
    t_fp16 = torch.empty(16, dtype=torch.float16)
    tfl.launch_triton_fast(jit, (2, 3), ("k2",), (t_bf16, 32, 100), device_index=0)
    assert len(jit.jit_calls) == 1

    # Matching dtype, divisible-by-16 specialized int, and i32 unspecialized int hit direct launch.
    tfl.launch_triton_fast(jit, (4, 3), ("k2",), (t_bf16, 48, 250), device_index=0)
    assert len(jit.jit_calls) == 1
    assert len(launcher.calls) == 1
    assert launcher.calls[0][0:4] == (4, 3, 1, 555)

    # Non-divisible-by-16 int trips specialization guard -> safe JIT fallback.
    tfl.launch_triton_fast(jit, (4, 3), ("k2",), (t_bf16, 17, 250), device_index=0)
    assert len(jit.jit_calls) == 2
    assert len(launcher.calls) == 1

    # Unspecialized int overflowing i32 (>= 2**31) trips i32-range guard -> safe JIT fallback.
    tfl.launch_triton_fast(jit, (4, 3), ("k2",), (t_bf16, 48, 1 << 31), device_index=0)
    assert len(jit.jit_calls) == 3
    assert len(launcher.calls) == 1

    # Wrong tensor dtype trips dtype guard -> safe JIT fallback.
    tfl.launch_triton_fast(jit, (4, 3), ("k2",), (t_fp16, 48, 250), device_index=0)
    assert len(jit.jit_calls) == 4
    assert len(launcher.calls) == 1


def test_triton_fast_launch_refuses_none_args_and_guards_non_none_slots(monkeypatch):
    tfl.clear_triton_fast_launch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    monkeypatch.setattr(tfl, "_current_stream_handle", lambda _dev: 999)

    launcher = _FakeLauncher()
    compiled = _FakeCompiledKernel(launcher, sig_len=2)
    params = [_FakeParam(no_align=True), _FakeParam(do_not_specialize=True)]
    jit = _FakeJitFn(params, compiled)

    t = torch.empty(8, dtype=torch.bfloat16)
    # None in a runtime slot on cold call refuses caching so a later tensor never replays a None-specialized cubin.
    tfl.launch_triton_fast(jit, (1,), ("k_none",), (None, 1.0), device_index=0)
    tfl.launch_triton_fast(jit, (1,), ("k_none",), (t, 1.0), device_index=0)
    assert len(jit.jit_calls) == 2
    assert len(launcher.calls) == 0

    # Non-None cold call caches, and a later None in any runtime slot trips the guard and falls back safely.
    tfl.launch_triton_fast(jit, (1,), ("k_ok",), (t, 1.0), device_index=0)
    tfl.launch_triton_fast(jit, (1,), ("k_ok",), (t, 2.0), device_index=0)
    assert len(launcher.calls) == 1
    tfl.launch_triton_fast(jit, (1,), ("k_ok",), (t, None), device_index=0)
    tfl.launch_triton_fast(jit, (1,), ("k_ok",), (None, 2.0), device_index=0)
    assert len(launcher.calls) == 1
    assert len(jit.jit_calls) == 5


def test_triton_fast_launch_interpret_mode_returns_none(monkeypatch):
    tfl.clear_triton_fast_launch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    jit = _FakeJitFn([_FakeParam()], compiled=None)
    t = torch.empty(8, dtype=torch.bfloat16)
    tfl.launch_triton_fast(jit, (1,), ("k3",), (t,), device_index=0)
    tfl.launch_triton_fast(jit, (1,), ("k3",), (t,), device_index=0)
    assert len(jit.jit_calls) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
