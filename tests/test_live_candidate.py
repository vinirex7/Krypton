import sqlite3
import unittest
from decimal import Decimal as D
from unittest.mock import Mock, patch

from krypton import Runner, State, startup
from kraken_futures import KrakenClient
from live_budget import KEY, configure_live_budget
from strategy import BAR

def row(kind, old, new, label="flex", asset="USD", id=2):
    return {"info": kind, "old_balance": old, "new_balance": new,
            "margin_account": label, "asset": asset, "id": id}

class LiveBudgetTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.state = State(self.db)
        self.api = Mock(spec=KrakenClient)
        self.api.position.return_value = D(0), D(0)
        self.api.open_orders.return_value = []
        env = patch.dict("os.environ", {"KRYPTON_KRAKEN_LEDGER_ACCOUNT": "flex"})
        env.start()
        self.addCleanup(env.stop)
        mock = patch("live_budget.snapshot", return_value=("uid", 1, D("17.51"), D(0), D("17.51"), []))
        self.snapshot = mock.start()
        self.addCleanup(mock.stop)

    def test_allocate_actual_wallet_and_persist(self):
        configure_live_budget(self.api, self.state)
        restored = State(self.db)
        self.assertEqual(restored.data[KEY]["initial_usd"], "17.51")
        self.assertEqual(restored.data["peak"], "17.51")
        configure_live_budget(self.api, restored)
        self.snapshot.assert_called_once()

    def test_initial_balance_has_no_fixed_ceiling(self):
        self.snapshot.return_value = ("uid", 1, D("10000"), D(0), D("10000"), [])
        configure_live_budget(self.api, self.state)
        self.assertEqual(self.state.data[KEY]["initial_usd"], "10000")

    def test_reject_existing_order(self):
        self.api.open_orders.return_value = [{}]
        with self.assertRaises(RuntimeError):
            configure_live_budget(self.api, self.state)

    def test_reject_unfunded_or_partly_locked_wallet(self):
        for wallet, free in [("0", "0"), ("17.51", "10")]:
            self.snapshot.return_value = ("uid", 1, D(wallet), D(0), D(free), [])
            with self.assertRaises(RuntimeError):
                configure_live_budget(self.api, self.state)

    def assert_entry_size(self, wallet, available, module, expected):
        with patch("demo_budget.initial_budget", return_value=(D("18"), D("5.55"), "2026-11-27")):
            configure_live_budget(self.api, self.state, pilot=True)
        self.snapshot.return_value = ("uid", 2, D(wallet), D(0), D(available),
                                      [row("futures trade", "17.51", wallet)])
        self.api.now.return_value = BAR + 1000
        self.api.protections.return_value = []
        self.api.bar_open.return_value = D("10000")
        self.api.price.return_value = D("10000")
        lot = {"stepSize": D(".0001"), "minQty": D(".0001"), "maxQty": D("100")}
        self.api.filters.return_value = {"LOT_SIZE": lot, "MARKET_LOT_SIZE": lot,
                                       "MIN_NOTIONAL": {"notional": D(0)}}
        self.api.open_position.return_value = {"status": "NEW"}
        runner = Runner(self.api, self.state, "KSL2")
        runner.market = Mock(return_value=(None, None))
        with patch("krypton.select_entry", return_value=(module, D("100"))):
            runner.tick()
        self.assertEqual(D(self.api.open_position.call_args.args[0]), D(expected))
        self.assertEqual(self.state.data[KEY]["initial_usd"], "17.51")

    def test_long_reinvests_gains_above_initial_allocation(self):
        self.assert_entry_size("40", "40", "long_breakout", ".0016")

    def test_short_reinvests_gains_above_initial_allocation(self):
        self.assert_entry_size("40", "40", "candle", ".0048")

    def test_losses_and_drawdown_reduce_size(self):
        self.assert_entry_size("12", "10", "long_breakout", ".0001")

    def test_available_margin_still_caps_size(self):
        self.assert_entry_size("40", "5", "candle", ".0009")

    def test_live_state_not_reusable_as_demo(self):
        configure_live_budget(self.api, self.state)
        with self.assertRaises(RuntimeError):
            startup(self.api, self.state, "KSL2", demo_100_brl=True)

class LiveProtectionTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock(spec=KrakenClient)
        self.api.filters.return_value = {"PRICE_FILTER": {"tickSize": D(1)}}
        self.state = Mock()
        self.state.data = {KEY: {"initial_usd": "17.51"}}
        self.runner = Runner(self.api, self.state, "KSL2")
        self.trade = {"id": "KSL2-0", "bar": 0, "module": "candle", "atr": "100"}
        self.amount, self.price = D("-.0001"), D("60000")

    def test_initial_stop_independently_confirmed(self):
        def snapshot():
            args = self.api.protect_position.call_args.args
            return [{"clientAlgoId": args[2], "orderType": args[0], "side": "BUY",
                     "triggerPrice": args[1], "quantity": args[3], "algoId": "new"}]
        self.api.protections.side_effect = snapshot
        self.runner.protect(self.trade, self.amount, self.price, 0, [])
        self.api.close_position.assert_not_called()
        self.api.protections.assert_called_once()

    def test_missing_initial_stop_attempts_reduce_only_exit(self):
        self.api.protections.return_value = []
        with self.assertRaises(ValueError):
            self.runner.protect(self.trade, self.amount, self.price, 0, [])
        self.api.close_position.assert_called_once_with("0.0001", long=False)

    def test_network_failure_preserves_adequate_old_stop(self):
        old = {"clientAlgoId": "KSL2-0-old", "orderType": "STOP_MARKET", "side": "BUY",
               "triggerPrice": "60300", "quantity": "0.0001", "algoId": "old"}
        self.api.protections.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.runner.protect(self.trade, self.amount, self.price, 0, [old])
        self.api.cancel.assert_not_called()
        self.api.close_position.assert_not_called()

    def test_wrong_quantity_old_stop_not_adequate(self):
        old = {"clientAlgoId": "KSL2-0-old", "orderType": "STOP_MARKET", "side": "BUY",
               "triggerPrice": "60300", "quantity": "0.00001", "algoId": "old"}
        self.api.protections.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.runner.protect(self.trade, self.amount, self.price, 0, [old])
        self.api.close_position.assert_called_once_with("0.0001", long=False)
        self.api.cancel.assert_not_called()

    def test_restart_with_resting_stop_does_not_resubmit_entry(self):
        self.state.data.update(trade={"id": "KSL2-0", "bar": 0, "module": "candle",
                                      "atr": "100", "qty": "0.0001", "confirmed": True},
                               seen=0, peak="17.51")
        self.api.now.return_value = 1000
        self.api.position.return_value = self.amount, self.price
        self.api.protections.return_value = [
            {"clientAlgoId": "KSL2-0-s", "orderType": "STOP_MARKET", "side": "BUY",
             "triggerPrice": "60250", "quantity": "0.0001", "algoId": "existing"}]
        self.runner.tick()
        self.api.protect_position.assert_not_called()
        self.api.open_position.assert_not_called()
        self.api.close_position.assert_not_called()

    def test_long_stop_uses_sell_side(self):
        trade = {"id": "KSL2-L-0", "bar": 0, "module": "long_breakout", "atr": "100"}
        def snapshot():
            args = self.api.protect_position.call_args.args
            return [{"clientAlgoId": args[2], "orderType": args[0], "side": "SELL",
                     "triggerPrice": args[1], "quantity": args[3], "algoId": "new"}]
        self.api.protections.side_effect = snapshot
        self.runner.protect(trade, D(".0001"), self.price, 0, [])
        self.assertEqual(self.api.protect_position.call_count, 2)
        self.api.close_position.assert_not_called()
