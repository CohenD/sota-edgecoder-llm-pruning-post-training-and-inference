"""Append-only compute ledger with hard budget enforcement.

Every remote job must `reserve()` its worst-case cost before launch and `commit()` the
measured cost afterwards. Reservations are refused when the approved budget would be
exceeded. The approved budget lives OUTSIDE git (default ``private/compute/budget.yaml``).
If it is missing, the approved limit is zero, so no paid job can start until the owner
approves a budget.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from edgecoder.feasibility.specs import CONFIG_DIR

DEFAULT_LEDGER = Path("private/compute/ledger.jsonl")
DEFAULT_BUDGET = Path("private/compute/budget.yaml")


class BudgetExceeded(RuntimeError):
    pass


class UnknownRate(RuntimeError):
    pass


@dataclass(frozen=True)
class Rate:
    provider: str
    accelerator: str
    low: float | None
    high: float | None
    verified: bool = False

    def worst_case(self, hours: float) -> float:
        if self.high is None:
            raise UnknownRate(f"no CU rate for {self.provider}/{self.accelerator}; measure it first")
        return self.high * hours


def load_rates(path: str | Path | None = None) -> dict[tuple[str, str], Rate]:
    data = yaml.safe_load(Path(path or CONFIG_DIR / "compute" / "rates.yaml").read_text())
    rates = {}
    for provider, block in data.items():
        for acc, r in (block.get("accelerators") or {}).items():
            rates[(provider, acc)] = Rate(provider, acc, r.get("low"), r.get("high"), bool(r.get("verified")))
    return rates


@dataclass
class Approval:
    limit_cu: float = 0.0
    per_job_cap_cu: float | None = None
    max_job_hours: float | None = None
    allowed: list[str] = field(default_factory=list)  # "provider/ACCEL" entries; empty = none allowed
    approved_by: str | None = None
    approved_on: str | None = None

    @classmethod
    def load(cls, path: str | Path = DEFAULT_BUDGET) -> Approval:
        p = Path(path)
        if not p.exists():
            return cls()
        d = yaml.safe_load(p.read_text()) or {}
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Entry:
    kind: str  # reserve | commit | release | note
    job_id: str
    provider: str = ""
    accelerator: str = ""
    hours: float = 0.0
    cu: float = 0.0
    note: str = ""
    ts: float = field(default_factory=time.time)


class Ledger:
    def __init__(self, path: str | Path = DEFAULT_LEDGER, approval: Approval | None = None,
                 rates: dict[tuple[str, str], Rate] | None = None):
        self.path = Path(path)
        self.approval = approval if approval is not None else Approval.load()
        self.rates = rates if rates is not None else load_rates()

    # ---- reading
    def entries(self) -> list[Entry]:
        if not self.path.exists():
            return []
        return [Entry(**json.loads(line)) for line in self.path.read_text().splitlines() if line.strip()]

    def _state(self):
        open_res: dict[str, Entry] = {}
        spent = 0.0
        for e in self.entries():
            if e.kind == "reserve":
                open_res[e.job_id] = e
            elif e.kind == "commit":
                spent += e.cu
                open_res.pop(e.job_id, None)
            elif e.kind == "release":
                open_res.pop(e.job_id, None)
        return spent, open_res

    def spent(self) -> float:
        return self._state()[0]

    def reserved(self) -> float:
        return sum(e.cu for e in self._state()[1].values())

    def remaining(self) -> float:
        spent, open_res = self._state()
        return self.approval.limit_cu - spent - sum(e.cu for e in open_res.values())

    # ---- writing
    def _append(self, e: Entry) -> Entry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(e)) + "\n")
        return e

    def quote(self, provider: str, accelerator: str, hours: float) -> float:
        rate = self.rates.get((provider, accelerator))
        if rate is None:
            raise UnknownRate(f"{provider}/{accelerator} not in rates table")
        return rate.worst_case(hours)

    def reserve(self, job_id: str, provider: str, accelerator: str, hours: float, note: str = "") -> Entry:
        a = self.approval
        if job_id in self._state()[1]:
            raise ValueError(f"job {job_id} already has an open reservation")
        cu = self.quote(provider, accelerator, hours)
        if cu > 0:
            key = f"{provider}/{accelerator}"
            if key not in a.allowed:
                raise BudgetExceeded(f"{key} is not in the approved accelerator list {a.allowed}")
            if a.max_job_hours is not None and hours > a.max_job_hours:
                raise BudgetExceeded(f"{hours} h exceeds the per-job cap of {a.max_job_hours} h")
            if a.per_job_cap_cu is not None and cu > a.per_job_cap_cu:
                raise BudgetExceeded(f"worst case {cu:.2f} CU exceeds the per-job cap of {a.per_job_cap_cu} CU")
            if cu > self.remaining() + 1e-9:
                raise BudgetExceeded(f"worst case {cu:.2f} CU exceeds the remaining approved budget "
                                     f"{self.remaining():.2f} CU (limit {a.limit_cu})")
        return self._append(Entry("reserve", job_id, provider, accelerator, hours, cu, note))

    def commit(self, job_id: str, hours: float, cu: float | None = None, note: str = "") -> Entry:
        res = self._state()[1].get(job_id)
        if res is None:
            raise ValueError(f"no open reservation for job {job_id}")
        if cu is None:  # no measured CU: charge the worst-case rate for the measured hours
            cu = self.quote(res.provider, res.accelerator, hours)
        return self._append(Entry("commit", job_id, res.provider, res.accelerator, hours, cu, note))

    def release(self, job_id: str, note: str = "") -> Entry:
        return self._append(Entry("release", job_id, note=note))

    def summary(self) -> dict:
        spent, open_res = self._state()
        return {"limit_cu": self.approval.limit_cu, "spent_cu": round(spent, 3),
                "reserved_cu": round(sum(e.cu for e in open_res.values()), 3),
                "remaining_cu": round(self.remaining(), 3), "open_jobs": sorted(open_res)}
