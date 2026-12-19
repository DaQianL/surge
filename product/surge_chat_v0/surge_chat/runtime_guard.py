"""Runtime no-gradient guard.

Hard runtime contract of SurgeChat v0 (see README):
  * inference only: no backward(), no autograd.grad(), no optimizer.step();
  * all model / neural-field work runs with grad disabled;
  * the guard *actively blocks* those calls in-process while a session is open,
    so a stray training call fails loudly instead of silently mutating weights.

The guard is entered once by ChatEngine at startup and exited at close(). It is
also a context manager so tests can exercise it directly.
"""
from __future__ import annotations

import torch
import torch.optim


class RuntimeGuardError(RuntimeError):
    """Raised when runtime code attempts a forbidden training operation."""


def _all_subclasses(cls):
    out = []
    for sub in cls.__subclasses__():
        out.append(sub)
        out.extend(_all_subclasses(sub))
    return out


class NoGradRuntime:
    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.active = False
        self.backward_calls = 0
        self.autograd_grad_calls = 0
        self.optimizer_steps = 0
        self.model_calls = 0
        self.grad_enabled_model_calls = 0
        self._prev_grad_mode = None
        self._orig = {}

    # -- patching ---------------------------------------------------------
    def _install(self) -> None:
        if not self.enabled:
            return
        self._orig["tensor_backward"] = torch.Tensor.backward
        self._orig["autograd_backward"] = torch.autograd.backward
        self._orig["autograd_grad"] = torch.autograd.grad

        guard = self

        def blocked_backward(*args, **kwargs):
            guard.backward_calls += 1
            raise RuntimeGuardError(
                "SurgeChat runtime forbids backward(): this product is inference-only "
                "(no per-message backprop, no fine-tuning at runtime)."
            )

        def blocked_grad(*args, **kwargs):
            guard.autograd_grad_calls += 1
            raise RuntimeGuardError(
                "SurgeChat runtime forbids torch.autograd.grad(): inference-only product."
            )

        def blocked_step(*args, **kwargs):
            guard.optimizer_steps += 1
            raise RuntimeGuardError(
                "SurgeChat runtime forbids optimizer.step(): no runtime optimisation."
            )

        torch.Tensor.backward = blocked_backward
        torch.autograd.backward = blocked_backward
        torch.autograd.grad = blocked_grad
        # Patch step() on Optimizer and every subclass that overrides it (SGD/Adam/...).
        self._orig["optimizer_steps"] = []
        for cls in [torch.optim.Optimizer] + _all_subclasses(torch.optim.Optimizer):
            if "step" in cls.__dict__:
                self._orig["optimizer_steps"].append((cls, cls.__dict__["step"]))
                cls.step = blocked_step

    def _uninstall(self) -> None:
        if not self.enabled or not self._orig:
            return
        torch.Tensor.backward = self._orig["tensor_backward"]
        torch.autograd.backward = self._orig["autograd_backward"]
        torch.autograd.grad = self._orig["autograd_grad"]
        for cls, orig in self._orig.get("optimizer_steps", []):
            cls.step = orig
        self._orig = {}

    # -- context manager ---------------------------------------------------
    def __enter__(self):
        if self.active:
            return self
        self._prev_grad_mode = torch.is_grad_enabled()
        self._install()
        torch.set_grad_enabled(False)
        self.active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.active:
            return False
        self._uninstall()
        if self._prev_grad_mode is not None:
            torch.set_grad_enabled(self._prev_grad_mode)
        self.active = False
        return False

    # -- checks / bookkeeping ---------------------------------------------
    def require_no_grad(self, where: str = "runtime") -> None:
        if torch.is_grad_enabled():
            raise RuntimeGuardError(f"grad mode is enabled inside {where}; runtime must run under no_grad")
        self.model_calls += 1

    def summary(self) -> dict:
        return {
            "guard_enabled": self.enabled,
            "guard_active": self.active,
            "backward_calls_blocked": self.backward_calls,
            "autograd_grad_calls_blocked": self.autograd_grad_calls,
            "optimizer_steps_blocked": self.optimizer_steps,
            "tracked_model_calls": self.model_calls,
            "grad_enabled_model_calls": self.grad_enabled_model_calls,
            "ok": self.backward_calls == 0 and self.autograd_grad_calls == 0
                  and self.optimizer_steps == 0 and self.grad_enabled_model_calls == 0,
        }
