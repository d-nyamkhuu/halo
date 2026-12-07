"""CPU tests for manual Python GC control and once-per-choice backend reporting."""

from __future__ import annotations

import gc
import logging

import pytest

from halo import log as halo_log
from halo.runtime.manual_gc import TrainingGCController, manual_gc_enabled, manual_gc_interval


def test_training_gc_controller_lifecycle(monkeypatch):
    was_enabled = gc.isenabled()
    gc.enable()
    try:
        monkeypatch.setenv("HALO_MANUAL_GC", "1")
        monkeypatch.setenv("HALO_MANUAL_GC_INTERVAL", "2")
        assert manual_gc_enabled() is True
        assert manual_gc_interval() == 2

        ctrl = TrainingGCController()
        with ctrl:
            assert gc.isenabled() is True
            ctrl.step_end()  # step 1: freezes and disables
            assert gc.isenabled() is False
            ctrl.step_end()  # step 2: periodic gen-1 collect, stays disabled
            assert gc.isenabled() is False
        assert gc.isenabled() is True

        monkeypatch.setenv("HALO_MANUAL_GC", "0")
        assert manual_gc_enabled() is False
        ctrl_off = TrainingGCController()
        with ctrl_off:
            ctrl_off.step_end()
            assert gc.isenabled() is True
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def test_manual_gc_defaults(monkeypatch):
    monkeypatch.delenv("HALO_MANUAL_GC", raising=False)
    monkeypatch.delenv("HALO_MANUAL_GC_INTERVAL", raising=False)
    assert manual_gc_enabled() is True
    assert manual_gc_interval() == 50


def test_report_backend_logs_once_per_component_choice(monkeypatch, caplog):
    halo_log.reset_backend_reports()
    try:
        monkeypatch.delenv("RANK", raising=False)
        with caplog.at_level(logging.INFO, logger=halo_log.__name__):
            halo_log.report_backend("gc_plan", "every_2", fractional="off", skipped=None)
            halo_log.report_backend("gc_plan", "every_2", fractional="on")
            monkeypatch.setenv("RANK", "3")
            halo_log.report_backend("gc_plan", "fractional", unchecked=4)
        messages = [rec.getMessage() for rec in caplog.records]
        assert messages == [
            "[halo-backend] rank=0 component=gc_plan choice=every_2 fractional=off",
            "[halo-backend] rank=3 component=gc_plan choice=fractional unchecked=4",
        ]
    finally:
        halo_log.reset_backend_reports()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
