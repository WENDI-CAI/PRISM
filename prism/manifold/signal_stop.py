"""Turn rank signals into a coordinated stop at a checkpoint-safe boundary."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal

import torch
import torch.distributed as dist


class SignalStopRequest:
    """Signal handlers only record intent; collectives run in the training loop.

 Send SIGTERM/SIGINT to a training rank, not to the torchrun supervisor (which
 can forcibly kill workers before a large validation/checkpoint completes).
 DataLoader children must retain their normal termination behavior even when
 they inherit this handler through fork.
 """

    def __init__(self):
        self.requested = False
        self.signal_number = 0
        self._owner_pid = os.getpid()
        self._previous = {}
        self._flag = None
        self._control_path = None
        self._control_record = None

    def _handle(self, signum, frame):
        if os.getpid() != self._owner_pid:
            previous = self._previous.get(signum, signal.SIG_DFL)
            if callable(previous):
                previous(signum, frame)
            elif previous != signal.SIG_IGN:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
            return
        self.requested = True
        self.signal_number = signum

    def install(self):
        if self._previous:
            return self
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handle)
        return self

    def publish_ready(self, run_dir: str | Path) -> None:
        """Rank zero advertises its installed handler; this is not a checkpoint."""
        if not self._previous or os.getpid() != self._owner_pid:
            raise RuntimeError("only the owning rank can publish an installed stop handler")
        ticks = Path(f"/proc/{self._owner_pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        self._control_path = Path(run_dir) / "stop_control.json"
        self._control_record = {
            "schema": "prism.stop-control.v1", "ready": True,
            "pid": self._owner_pid, "process_start_ticks": ticks,
            "signal": "SIGTERM", "boundary": "completed_update_and_due_validation",
        }
        self._write_control(self._control_record)

    def _write_control(self, record: dict) -> None:
        temporary = self._control_path.with_name(f".{self._control_path.name}.{self._owner_pid}.tmp")
        try:
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            os.replace(temporary, self._control_path)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
 # Mark not-ready before restoring default signal behavior. A stale
 # record from a crashed process is rejected by its PID/starttime bind.
        if self._control_path is not None and os.getpid() == self._owner_pid:
            try:
                current = json.loads(self._control_path.read_text())
                if (current.get("pid"), current.get("process_start_ticks")) == (
                        self._control_record["pid"], self._control_record["process_start_ticks"]):
                    self._write_control({**self._control_record, "ready": False,
                                         "status": "handler_closed", "requested": self.requested})
            except (OSError, ValueError):
 # Restoring signal handlers must not hide the training error.
                pass
        for signum, previous in self._previous.items():
            if signal.getsignal(signum) == self._handle:
                signal.signal(signum, previous)
        self._previous.clear()

    def synchronize(self, device: torch.device, distributed: bool) -> bool:
        """All ranks call in the same order after a complete optimizer update."""
        if self._flag is None:
            self._flag = torch.empty((), dtype=torch.int32, device=device)
        self._flag.fill_(int(self.requested))
        if distributed:
            dist.all_reduce(self._flag, op=dist.ReduceOp.MAX)
        globally_requested = bool(self._flag)
 # A signal can arrive after fill_/during the collective. Retain it for
 # the next boundary, but do not let one rank exit ahead of consensus.
 # Only ever publish True here: a read-modify-write of requested could
 # overwrite a signal delivered between its read and assignment.
        if globally_requested:
            self.requested = True
        return globally_requested
