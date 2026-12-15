"""Risk manager. Every order the bot wants to place goes through here first.
Shared by the backtester and the live trader so they follow the same rules."""
import json
from dataclasses import dataclass
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / "logs" / "risk_state.json"


@dataclass
class RiskLimits:
    max_position_pct: float
    max_total_exposure: float
    max_positions: int
    daily_loss_limit_pct: float
    max_drawdown_kill_pct: float
    stop_loss_pct: float
    max_order_value: float
    min_order_value: float


def choose_targets(probs: dict[str, float], held: set[str], equity: float,
                   lim: RiskLimits, buy_th: float, sell_th: float) -> dict[str, float]:
    """Return target dollar value per symbol.
    - Keep a held symbol while P(up) >= sell_th (hysteresis avoids churning).
    - Open new ones only if P(up) >= buy_th.
    - Rank by confidence, cap count, cap size, cap total exposure."""
    keep = {s: p for s, p in probs.items() if s in held and p >= sell_th}
    new = {s: p for s, p in probs.items() if s not in held and p >= buy_th}
    ranked = sorted({**keep, **new}.items(), key=lambda kv: kv[1], reverse=True)
    ranked = ranked[: lim.max_positions]
    if not ranked:
        return {}
    # Size by conviction (how far above 50%), then apply caps.
    edge = {s: max(p - 0.5, 0.01) for s, p in ranked}
    tot = sum(edge.values())
    budget = equity * lim.max_total_exposure
    targets = {s: min(budget * e / tot, equity * lim.max_position_pct) for s, e in edge.items()}
    return targets


def clamp_order(value: float, lim: RiskLimits) -> float:
    """Cap order size; drop orders too small to bother with."""
    if abs(value) < lim.min_order_value:
        return 0.0
    return max(-lim.max_order_value, min(lim.max_order_value, value))


class Guard:
    """Kill switches that persist between runs (live trading)."""

    def __init__(self, lim: RiskLimits):
        self.lim = lim
        STATE.parent.mkdir(exist_ok=True)
        self.s = json.loads(STATE.read_text()) if STATE.exists() else {"peak_equity": 0, "halted": False}

    def save(self):
        STATE.write_text(json.dumps(self.s, indent=2))

    def check(self, equity: float, last_equity: float) -> tuple[bool, str]:
        if self.s.get("halted"):
            return False, f"HALTED: {self.s.get('reason')}. Delete logs/risk_state.json to reset after reviewing."
        self.s["peak_equity"] = max(self.s.get("peak_equity", 0), equity)
        dd = 1 - equity / self.s["peak_equity"] if self.s["peak_equity"] else 0
        if dd >= self.lim.max_drawdown_kill_pct:
            self.s.update(halted=True, reason=f"drawdown {dd:.1%} from peak")
            self.save()
            return False, f"KILL SWITCH: equity is {dd:.1%} below peak. Bot halted."
        day = equity / last_equity - 1 if last_equity else 0
        if day <= -self.lim.daily_loss_limit_pct:
            self.save()
            return False, f"Daily loss limit hit ({day:.1%}). No trades today."
        self.save()
        return True, "ok"
