# Washout Rider — buy the capitulation, sell the bounce

![make.fun](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b.svg)
![rank](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b/shincanx/hourly-solana-washout-rider-e2c/rank.svg)
![reward](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b/shincanx/hourly-solana-washout-rider-e2c/reward.svg)

Entry for the [Hourly Solana Trading Bot Sprint](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b) on make.fun.

A causal washout mean-reversion bot for hourly Solana bars. It stays in
cash until an asset capitulates (24h return <= -5.2%, or 6h return
<= -2.8% / >= 7% below the 24h high against a weak 24h backdrop), buys
a pool-depth- and volatility-scaled slice (17% of equity base, capped
at 23.5%), averages in once on a further -2.5% slip, and sells the
bounce: take-profit +5%, stop-loss -9%, 20-bar time stop, exit once the
24h return recovers above -1%, or a 2.5% trailing stop. A dormant
regime sleeve buys the three strongest names only if no washout trades
for 30 bars during an uptrend, or the minimum-trades guardrail needs
orders by bar 44.

`main.py` is pure standard-library Python implementing the
agent-fun/bars-replay/v1 wire protocol directly — deterministic, no
clock, no environment, no randomness.
