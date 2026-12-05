"""Run the frozen minute simulator with an exact arrival-fixed parent quantity.

Only the frozen study's quantity whitelist and planner allocation guard are
specialized here. The cloned module still executes the original simulator body,
with its clock, quality, ledger, fill, cash and cancellation checks intact.
"""

from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from types import ModuleType
import hashlib
import sys

from orderbook import long_deadline_optimizer as frozen_optimizer
from orderbook import minute_deadline_purchasing as frozen_minute
from orderbook.portfolio_acquisition import AcquisitionConfig
from orderbook.python_data import DataError

D = Decimal
TIERS = (1000, 10000, 100000, 1000000, 10000000)


def load_isolated(source, name, changes):
    """Specialize unique known clauses without updating the frozen module."""
    path = Path(source.__file__)
    content = path.read_bytes()
    pinned = {
        "minute_deadline_purchasing.py": "85cd357454fed3796eaeda3b670df00d9d55cd0c8dc813545f2c31bd06467deb",
        "long_deadline_optimizer.py": "35b9f736cc86814889274d443673c5f86eb7f57ca4cf052999a34362e10e99d7",
    }
    if hashlib.sha256(content).hexdigest() != pinned[path.name]:
        raise DataError(f"Frozen research source changed in {path.name}")
    text = content.decode("utf-8")
    for old, new in changes:
        if text.count(old) != 1:
            raise DataError(f"Frozen source clause changed in {path.name}")
        text = text.replace(old, new)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = source.__package__
    # Dataclasses need a module namespace during class definition. Register only
    # the new research-specific name and leave the original module untouched.
    sys.modules[name] = module
    exec(compile(text, str(path), "exec"), module.__dict__)
    return module, hashlib.sha256(text.encode()).hexdigest()


optimizer, optimizer_sha256 = load_isolated(
    frozen_optimizer,
    "orderbook._dollar_terminal_reachable_optimizer",
    [
        (
            "or terminal>R or dq>Q or Q/dq>200 or len(u)<3",
            "or terminal>R or Q>1000000 or dq!=5 or len(u)<3",
        ),
        (
            """    residuals=[R-k*dq for k in range(int(R//dq)+1) if R-k*dq>0]+[Decimal(0)]
    states=sorted(set(residuals));indices={r:i for i,r in enumerate(states)}
    if terminal not in indices:raise DataError('Terminal residual is outside original quantity lattice')
    # Purchases are nonnegative. A state below the terminal cannot ever return
    # to it; removing it leaves every feasible edge and tie order unchanged.
    states=[r for r in states if r>=terminal];indices={r:i for i,r in enumerate(states)}""",
            """    tranche=R-terminal
    if terminal and tranche % dq:
        raise DataError('Terminal residual is outside original quantity lattice')
    if tranche>cap*len(L):
        q=min(cap,R)
        return dict(feasible=False,quantity=float(q),quantity_exact=str(q),plan=[],plan_exact=[],
            objective=np.nan,reason='finite_grid_infeasible_common_fastest_recovery')
    # Generate the same terminal-reachable slice directly. When R is smaller
    # than five, zero and the exact final residual remain the original actions.
    states=[R-k*dq for k in range(int(tranche//dq)+1) if R-k*dq>0]
    if terminal==0:
        states.append(Decimal(0))
    states=sorted(set(states))
    if len(states)>201:
        raise DataError('Terminal-reachable purchasing state grid exceeds its bound')
    indices={r:i for i,r in enumerate(states)}""",
        ),
    ],
)

engine, engine_sha256 = load_isolated(
    frozen_minute,
    "orderbook._dollar_minute_replay",
    [
        (
            "if cfg.quantity not in TARGETS or policy not in POLICIES or track not in",
            "if policy not in POLICIES or track not in",
        ),
        ("if not _capacity(row,float(Q)):", "if not _capacity(row,Q):"),
    ],
)
engine.optimize_long_deadline_plan = optimizer.optimize_long_deadline_plan


def check_forecast(provider, row, track, quantity):
    """Run original common-arm validation once for an immutable current point."""
    checked = getattr(provider, "validated_current_point", None)
    if checked is not None:
        return checked(row, track, quantity)
    return frozen_minute._forecast(provider, row, track, quantity)


engine._forecast = check_forecast


@dataclass(frozen=True)
class ReplayConfig:
    quantity: Decimal
    deadline_seconds: int
    operational_mode: str

    def validate(self):
        # Original gate checks every non-quantity field and the base policy
        # constants. Only parent-size validation differs in this isolated replay.
        frozen_minute.MinuteDeadlineConfig(
            quantity=200.,
            deadline_seconds=self.deadline_seconds,
            operational_mode=self.operational_mode,
        ).validate()
        if not isinstance(self.quantity, D) or not self.quantity.is_finite():
            raise DataError("Require finite exact dollar-derived parent quantity")
        if self.quantity <= 0 or self.quantity > 1_000_000:
            raise DataError("Exact dollar-derived parent quantity exceeds its bound")
        if self.quantity.as_tuple().exponent < -12:
            raise DataError("Dollar-derived parent quantity exceeds twelve decimal places")
        return self

    def acquisition_config(self):
        self.validate()
        return replace(AcquisitionConfig(quantity=200.), quantity=self.quantity)


