# Kelly staking (paper only)

The Kelly fraction for a bet at decimal odds o with win probability p is f = (p·o − 1)/(o − 1).
It maximises the long-run growth rate of a bankroll. Full Kelly is volatile, so the StatsNuke paper
ledger stakes a quarter of it, capped at 5% of the bankroll (Track S module 17). Nothing is ever
placed with a bookmaker: the ledger is a measurement tool.
