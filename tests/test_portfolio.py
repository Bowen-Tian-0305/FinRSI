import unittest
from math import sqrt

from finrsi.portfolio import Costs, backtest, performance


def sessions(n=7, horizon=5):
    rows = [dict(date=f"2026-01-{i+1:02}", bars={"A": dict(open=10, close=10)}) for i in range(n)]
    rows[0]["signals"] = [dict(symbol="A", horizon_sessions=horizon)]
    return rows


class PortfolioTests(unittest.TestCase):
    def test_known_close_next_open_and_costs(self):
        rows = sessions()
        rows[1]["bars"]["A"]["open"] = 8
        rows[5]["bars"]["A"]["close"] = 12
        report = backtest(rows, initial_cash=3000, slots=1)
        buy, sell = report["trades"]
        self.assertEqual((buy["shares"], buy["gross"], buy["price"]), (200, 1600, 8))
        self.assertEqual((buy["date"], sell["date"]), ("2026-01-02", "2026-01-06"))
        self.assertEqual((buy["commission"], sell["commission"]), (5, 5))
        self.assertEqual((buy["stamp_tax"], sell["stamp_tax"]), (0, 1.2))
        self.assertEqual(report["costs"], dict(commission=10, stamp_tax=1.2, slippage=.4))
        self.assertAlmostEqual(report["total_turnover"], 4000/3000)
        self.assertAlmostEqual(report["cumulative_return"], (800 - 11.6)/3000)
        self.assertEqual(report["curve"][-1]["cash"], 3788.4)

    def test_exact_cash_proportional_fee_and_gap(self):
        self.assertEqual(backtest(sessions(), slots=1, initial_cash=1005.1)["trades"][0]["cash_after"], 0)
        self.assertEqual(backtest(sessions(), slots=1, initial_cash=1005.09)["blocked_orders"][0]["reason"],
                         "below_one_lot")
        trade = backtest(sessions(), slots=1)["trades"][0]
        self.assertEqual(trade["commission"], 29.7)
        rows = sessions()
        rows[1]["bars"]["A"]["open"] = 10.5
        result = backtest(rows, slots=1, initial_cash=2010)
        self.assertEqual(result["blocked_orders"][0]["reason"], "insufficient_cash")
        self.assertEqual(result["trade_count"], 0)
        self.assertTrue(all(r["cash"] == 2010 for r in result["curve"]))

    def test_blocked_entry_never_repriced(self):
        for flag, reason in [({"limit_up": True}, "limit_up"), ({"suspended": True}, "suspended"),
                             ({"open": None}, "missing_open"), ({"open": float("nan")}, "missing_open")]:
            rows = sessions()
            rows[1]["bars"]["A"].update(flag)
            result = backtest(rows)
            self.assertEqual(result["blocked_orders"][0]["reason"], reason)
            self.assertEqual(result["trades"], [])
            self.assertEqual(result["nav"], [1] * 8)
            self.assertEqual(bool(result["bad_samples"]), reason == "missing_open")

    def test_delayed_exit_marks_drawdown_and_keeps_slot(self):
        rows = sessions(9)
        rows[5]["bars"]["A"].update(close=8, limit_down=True)
        rows[5]["signals"] = [dict(symbol="A")]
        rows[6]["bars"]["A"].update(close=1, suspended=True)
        rows[7]["bars"] = {}
        rows[8]["bars"]["A"]["close"] = 9
        report = backtest(rows, slots=1, initial_cash=2000, costs=Costs(0, 0, 0, 0))
        self.assertEqual([r["reason"] for r in report["blocked_orders"]],
                         ["limit_down", "no_free_slot", "suspended", "missing_close"])
        self.assertEqual(report["nav"][-4:], [.8, .8, .8, .9])
        self.assertAlmostEqual(report["max_drawdown"], .2)
        self.assertEqual(report["trades"][-1]["date"], rows[8]["date"])
        self.assertEqual(report["bad_samples"][0]["date"], rows[7]["date"])

    def test_overlapping_horizons_separate_sleeves(self):
        rows = sessions(21, 20)
        rows[1]["signals"] = [{"symbol": "A"}] * 2
        report = backtest(rows, slots=2, initial_cash=5000)
        self.assertEqual([(r["slot"], r["side"]) for r in report["trades"]],
                         [(0, "buy"), (1, "buy"), (1, "sell"), (0, "sell")])
        self.assertEqual([r["shares"] for r in report["trades"]], [200]*4)
        self.assertEqual(report["blocked_orders"][0]["reason"], "no_free_slot")
        self.assertEqual(report["trades"][-1]["date"], rows[20]["date"])
        self.assertEqual(report["curve"][2]["cash"], 989.6)
        self.assertEqual(len(backtest(rows[:3], slots=2)["open_positions"]), 2)

    def test_incomplete_clock_and_bad_data(self):
        rows = sessions(1)
        self.assertEqual(backtest(rows)["bad_samples"][0]["reason"], "missing_next_session")
        rows[0]["bars"] = {}
        self.assertEqual(backtest(rows)["bad_samples"][0]["reason"], "missing_decision_close")
        with self.assertRaises(ValueError):
            backtest(rows*2)
        with self.assertRaises(ValueError):
            backtest(sessions(horizon=1))

    def test_constant_compound_growth_has_no_sharpe(self):
        report = performance([1, 1.1, 1.21], 2)
        self.assertEqual(report["annualized_volatility"], 0)
        self.assertIsNone(report["sharpe"])

    def test_missing_mark_never_uses_future_close(self):
        rows = sessions()
        rows[1]["bars"]["A"] = {"open": 9}
        rows[2]["bars"]["A"] = {"close": 12}
        rows[5]["bars"]["A"] = {"close": 8, "limit_down": True}
        rows[6]["bars"]["A"] = {"suspended": True}
        result = backtest(rows, initial_cash=2000, slots=1, costs=Costs(0, 0, 0, 0))
        self.assertEqual(result["nav"][2:4], [1, 1.3])
        self.assertEqual(result["bad_samples"][0]["reason"], "missing_close")
        self.assertEqual(result["open_positions"][0]["mark"], 8)
        self.assertEqual(result["trade_count"], 1)
        self.assertEqual(result["curve"][-1]["cash"], 200)

    def test_performance_from_daily_returns(self):
        report = performance([1, 1.2, 1.08], 2)
        self.assertAlmostEqual(report["annualized_return"], .08)
        self.assertAlmostEqual(report["annualized_volatility"], .3)
        self.assertAlmostEqual(report["sharpe"], 1/3)
        self.assertAlmostEqual(report["max_drawdown"], .1)
        self.assertAlmostEqual(performance([1, 1.1, .99])["annualized_volatility"], .1*sqrt(504))
        self.assertIsNone(performance([1, 1, 1])["sharpe"])
