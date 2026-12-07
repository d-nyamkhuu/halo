"""Training-loop Python cyclic GC controller: freezes long-lived objects and disables GC during timed steps.

Eliminates unpredictable cyclic GC pauses and cross-rank jitter on distributed/launch-bound training runs.
Controlled by ``HALO_MANUAL_GC`` (default on; ``0`` leaves Python's automatic GC untouched) and
``HALO_MANUAL_GC_INTERVAL`` (steps between generation-1 collections, default ``50``; ``0`` collects only on exit)."""

from __future__ import annotations

import gc

from halo.env import env_flag, env_non_negative_int

_DEFAULT_GC_INTERVAL = 50


def manual_gc_enabled() -> bool:
    """Whether training steps freeze warm allocations and disable automatic cyclic GC (default on)."""
    return env_flag("HALO_MANUAL_GC", default=True)


def manual_gc_interval() -> int:
    """Steps between explicit generation-1 collections while manual GC is active (default 50; 0 = exit only)."""
    return env_non_negative_int("HALO_MANUAL_GC_INTERVAL", _DEFAULT_GC_INTERVAL)


class TrainingGCController:
    """Freezes warm allocations after step 1, disables automatic GC during steps, and restores GC on exit."""

    def __init__(self, *, enabled: bool | None = None, interval: int | None = None) -> None:
        self.enabled = manual_gc_enabled() if enabled is None else enabled
        self.interval = manual_gc_interval() if interval is None else interval
        self._was_enabled = False
        self._active = False
        self._frozen = False
        self._steps = 0

    def __enter__(self) -> TrainingGCController:
        if not self.enabled:
            return self
        self._was_enabled = gc.isenabled()
        self._active = True
        self._steps = 0
        return self

    def step_end(self) -> None:
        """Call once per optimizer step: freeze & disable after step 1, periodically collect gen-1 thereafter."""
        if not self._active:
            return
        self._steps += 1
        if self._steps == 1 and not self._frozen:
            gc.collect()
            if hasattr(gc, "freeze"):
                gc.freeze()
                self._frozen = True
            if self._was_enabled:
                gc.disable()
        elif self.interval > 0 and self._steps % self.interval == 0:
            gc.collect(1)

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._active:
            return
        self._active = False
        if self._frozen and hasattr(gc, "unfreeze"):
            gc.unfreeze()
            self._frozen = False
        if self._was_enabled:
            gc.enable()
            gc.collect()
