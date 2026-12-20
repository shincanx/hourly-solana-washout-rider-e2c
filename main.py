#!/usr/bin/env python3
"""Washout Rider - causal washout mean-reversion bot for agent-fun/bars-replay/v1.

Idea: in a downtrend the reliable hourly edge is not trend-following but
buying capitulation. The bot stays in cash until an asset washes out
(-5.2% in 24h, -2.8% in 6h, or >=7% below its 24h high), buys a
depth/volatility-scaled slice, averages in once if it slips another
2.5%, and sells the bounce: take-profit +5%, stop -9%, 20-bar time
stop, exit once the 24h return has recovered above -1% (after 6 bars),
or a 2.5% trailing stop off the best close since entry. Two bars of
cooldown follow every exit so the same washout is not bought twice.

A dormant regime sleeve insures the opposite tape: if no washout has
traded for 30 bars while the market is trending up, or fewer than 8
orders exist by bar 44 (the minimum-trades guardrail), it buys the
three strongest names instead. In a washout tape the sleeve never
fires, so it costs nothing there.

Wire protocol is implemented here directly (no vendor copy): newline
JSON on stdin (hello, batch..., done), one reply per batch on stdout.
Orders decided on bar k fill at bar k+1's open, so every decision uses
only bars already seen. Deterministic: no clock, no environment, no
randomness. Standard library only.
"""

import json
import math
import sys

PARAMS = {
    "min_history": 25,      # bars of history before any washout entry
    "thr24": -0.052,        # 24h return washout trigger
    "thr6": -0.028,         # 6h return washout trigger
    "thr_dd": 0.07,         # drawdown from 24h high trigger
    "base_size": 0.17,      # base fraction of equity per washout entry
    "max_size": 0.235,      # hard cap per entry (under the 25% weight cap)
    "avg_in_drop": -0.025,  # average in once at this unrealised loss
    "avg_in_size": 0.08,    # extra fraction of equity on average-in
    "take_profit": 0.05,
    "stop_loss": -0.09,
    "max_hold": 20,         # bars
    "recover_r24": -0.01,   # exit when 24h return recovers above this
    "recover_min_hold": 8,  # give the bounce at least 8 bars to develop
    "trail": 0.025,         # trailing stop off best close since entry
    "trail_arm": 0.015,     # only trail once up at least this much
    "cooldown": 2,          # bars after an exit before re-entry
    "max_positions": 7,
    "max_exposure": 0.97,   # fraction of equity across all positions
    "depth_ref": 700_000.0,  # pool depth (USDC) that earns full size
    "vol_ref": 0.020,       # hourly vol that earns full size
    "r24_confirm": -0.04,   # r6/dd triggers also need this 24h backdrop
    "min_entry_frac": 0.03,  # skip dust entries below this equity fraction
    "sleeve_size": 0.12,
    "sleeve_idle": 30,      # bars without a washout trade before sleeve
    "sleeve_gap": 24,       # min bars between sleeve activations
    "guardrail_bar": 44,    # check the min-trades guardrail here
    "guardrail_orders": 8,
    "max_slippage_bps": 600,
}


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class SymbolState:
    __slots__ = ("closes", "highs", "depth", "entry_seq", "peak_close",
                 "averaged", "sleeve", "cooldown_until", "was_held")

    def __init__(self):
        self.closes = []
        self.highs = []
        self.depth = None          # effective pool depth, USDC
        self.entry_seq = None      # seq where the position first appeared
        self.peak_close = 0.0
        self.averaged = False
        self.sleeve = False
        self.cooldown_until = -1
        self.was_held = False

    def ret(self, n):
        if len(self.closes) > n and self.closes[-1 - n] > 0:
            return self.closes[-1] / self.closes[-1 - n] - 1.0
        return None

    def drawdown24(self):
        if not self.closes:
            return 0.0
        hi = max(self.highs[-24:])
        return 1.0 - self.closes[-1] / hi if hi > 0 else 0.0

    def vol24(self):
        c = self.closes[-25:]
        if len(c) < 8:
            return 0.012
        rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1] > 0]
        if len(rets) < 7:
            return 0.012
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return math.sqrt(var) if var > 0 else 0.012


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.caps = hello["caps"]
        self.warmup = hello.get("warmup_bars", 0)
        self.state = {name: SymbolState() for name in self.symbols}
        self.orders_sent = 0
        self.last_washout_seq = -10 ** 9
        self.last_sleeve_seq = -10 ** 9
        self.next_id = 1

    # -- accounting helpers -------------------------------------------------
    def value_units(self, symbol, qty, price):
        s = self.symbols[symbol]
        return qty * price * 10 ** self.quote_scale // 10 ** (s["qty_scale"] + s["price_scale"])

    def order(self, side, symbol, amount):
        oid = "o%d" % self.next_id
        self.next_id += 1
        self.orders_sent += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": oid, "symbol": symbol,
                key: str(int(amount)),
                "max_slippage_bps": PARAMS["max_slippage_bps"]}

    def sized(self, st, base, equity, room):
        """Depth- and volatility-scaled notional, capped by weight room."""
        depth_factor = 1.0
        if st.depth:
            depth_factor = clamp(math.sqrt(st.depth / PARAMS["depth_ref"]), 0.80, 1.30)
        vol_factor = clamp(PARAMS["vol_ref"] / max(st.vol24(), 1e-6), 0.85, 1.15)
        frac = clamp(base * depth_factor * vol_factor, 0.05, PARAMS["max_size"])
        notional = int(equity * frac)
        if st.depth:
            # never pay more than ~30bps of pool impact on one order
            notional = min(notional, int(st.depth * 0.003) * 10 ** self.quote_scale)
        return max(0, min(notional, int(room * 0.99)))

    # -- main decision ------------------------------------------------------
    def on_batch(self, batch):
        seq = batch["seq"]
        rel = seq - self.warmup
        for bar in batch["bars"]:
            st = self.state.get(bar["symbol"])
            if st is None:
                continue
            st.closes.append(int(bar["c"]))
            st.highs.append(int(bar["h"]))
            depths = [int(d) for d in bar.get("c_depth") or [] if int(d) > 0]
            if depths:
                # effective depth of the hop chain, in USDC
                st.depth = 1.0 / sum(1.0 / (d / 1_000_000.0) for d in depths)
        if seq < self.warmup:
            return []

        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {p["symbol"]: p for p in account["positions"]}
        if equity <= 0:
            return []

        # track position lifecycles (entries, peaks, exits -> cooldown)
        for name, st in self.state.items():
            held = name in positions
            if held and not st.was_held:
                st.entry_seq = seq
                st.peak_close = st.closes[-1] if st.closes else 0
                st.averaged = False
            if held and st.closes:
                st.peak_close = max(st.peak_close, st.closes[-1])
            if not held and st.was_held:
                st.cooldown_until = seq + PARAMS["cooldown"]
                st.entry_seq = None
                st.sleeve = False
            st.was_held = held

        orders = []
        exposure = 0
        for name, p in positions.items():
            st = self.state[name]
            if st.closes:
                exposure += self.value_units(name, int(p["qty"]), st.closes[-1])

        # ---- exits and average-ins for held positions ----
        for name in sorted(positions):
            st = self.state[name]
            p = positions[name]
            qty = int(p["qty"])
            cost = int(p["cost_quote_units"])
            if not st.closes or qty <= 0 or cost <= 0:
                continue
            value = self.value_units(name, qty, st.closes[-1])
            pnl = value / cost - 1.0
            held_bars = seq - (st.entry_seq if st.entry_seq is not None else seq) + 1
            r24 = st.ret(24)
            exit_now = False
            if pnl >= PARAMS["take_profit"]:
                exit_now = True
            elif pnl <= (PARAMS["stop_loss"] if not st.sleeve else -0.06):
                exit_now = True
            elif held_bars >= PARAMS["max_hold"]:
                exit_now = True
            elif (not st.sleeve and held_bars >= PARAMS["recover_min_hold"]
                    and r24 is not None and r24 > PARAMS["recover_r24"]):
                exit_now = True
            elif st.sleeve and r24 is not None and r24 < -0.03 and held_bars >= 3:
                exit_now = True
            elif (st.peak_close > 0 and pnl > 0
                    and st.closes[-1] <= st.peak_close * (1.0 - PARAMS["trail"])
                    and (self.value_units(name, qty, int(st.peak_close)) / cost - 1.0)
                    >= PARAMS["trail_arm"]):
                exit_now = True
            if exit_now:
                orders.append(self.order("sell", name, qty))
                continue
            # average in once on a further slip (washout positions only)
            if (not st.sleeve and not st.averaged
                    and pnl <= PARAMS["avg_in_drop"] and held_bars >= 2):
                room = self.caps["max_weight_bps"] * equity // 10000 - value
                notional = self.sized(st, PARAMS["avg_in_size"], equity, room)
                notional = min(notional, int(cash * 0.99))
                if notional >= 1_000_000:
                    orders.append(self.order("buy", name, notional))
                    cash -= notional
                    exposure += notional
                    st.averaged = True

        # ---- washout entries, deepest first ----
        candidates = []
        for name, st in self.state.items():
            if name in positions or seq <= st.cooldown_until \
                    or len(st.closes) < PARAMS["min_history"]:
                continue
            r24, r6, dd = st.ret(24), st.ret(6), st.drawdown24()
            backdrop = r24 is not None and r24 <= PARAMS["r24_confirm"]
            washout = ((r24 is not None and r24 <= PARAMS["thr24"])
                       or (backdrop and r6 is not None and r6 <= PARAMS["thr6"])
                       or (backdrop and dd >= PARAMS["thr_dd"]))
            if washout:
                depth_score = min(r24 if r24 is not None else 0.0,
                                  r6 if r6 is not None else 0.0, -dd)
                candidates.append((depth_score, name))
        candidates.sort()
        open_count = len(positions)
        for _, name in candidates:
            if open_count >= PARAMS["max_positions"]:
                break
            if exposure >= equity * PARAMS["max_exposure"]:
                break
            st = self.state[name]
            room = self.caps["max_weight_bps"] * equity // 10000
            notional = self.sized(st, PARAMS["base_size"], equity, room)
            notional = min(notional, int(cash * 0.99),
                           int(equity * PARAMS["max_exposure"]) - exposure)
            if notional < max(1_000_000, equity * PARAMS["min_entry_frac"]):
                continue
            orders.append(self.order("buy", name, notional))
            cash -= notional
            exposure += notional
            open_count += 1
            self.last_washout_seq = rel
            st.sleeve = False

        # ---- dormant regime sleeve ----
        sleeve_due = False
        r24s = sorted(st.ret(24) for st in self.state.values()
                      if st.ret(24) is not None)
        median_r24 = r24s[len(r24s) // 2] if r24s else None
        uptrend = median_r24 is not None and median_r24 > 0.005
        idle = rel - self.last_washout_seq >= PARAMS["sleeve_idle"] \
            and rel >= PARAMS["sleeve_idle"]
        guardrail = rel in (PARAMS["guardrail_bar"], PARAMS["guardrail_bar"] + 12,
                            PARAMS["guardrail_bar"] + 20) \
            and self.orders_sent < PARAMS["guardrail_orders"]
        if guardrail:
            sleeve_due = True
        elif rel - self.last_sleeve_seq >= PARAMS["sleeve_gap"]:
            sleeve_due = idle and uptrend
        if sleeve_due and not candidates:
            ranked = []
            for name, st in self.state.items():
                if name in positions or seq <= st.cooldown_until or len(st.closes) < 7:
                    continue
                score = st.ret(24)
                if score is None:
                    score = st.ret(6) or 0.0
                ranked.append((-score, name))
            ranked.sort()
            bought = 0
            for neg_score, name in ranked:
                if bought >= 3 or open_count >= PARAMS["max_positions"]:
                    break
                if exposure >= equity * PARAMS["max_exposure"]:
                    break
                st = self.state[name]
                room = self.caps["max_weight_bps"] * equity // 10000
                notional = self.sized(st, PARAMS["sleeve_size"], equity, room)
                notional = min(notional, int(cash * 0.99),
                               int(equity * PARAMS["max_exposure"]) - exposure)
                if notional < 1_000_000:
                    continue
                orders.append(self.order("buy", name, notional))
                cash -= notional
                exposure += notional
                open_count += 1
                bought += 1
                st.sleeve = True
            if bought:
                self.last_sleeve_seq = rel

        return orders[: self.caps["max_orders_per_bar"]]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
