import sqlite3
import unittest
from decimal import Decimal as D
from unittest.mock import Mock

from krypton import Runner, State, startup
from kraken_futures import KrakenClient
from live_budget import KEY, configure_live_budget, sizing_cap

class LiveBudgetTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.state = State(self.db)
        self.api = Mock(spec=KrakenClient)
        self.api.position.return_value = D(0), D(0)
        self.api.open_orders.return_value = []
        self.api.balances.return_value = D("17.51"), D("17.51")
        self.fx = Mock(return_value=(D("18.04"), D("5.543"), "2026-11-27"))

    def test_allocate_actual_wallet_below_cap_and_persist(self):
        configure_live_budget(self.api, self.state, self.fx)
        restored = State(self.db)
        self.assertEqual(restored.data[KEY]["initial_usd"], "17.51")
        self.assertEqual(restored.data["peak"], "17.51")
        configure_live_budget(self.api, restored, self.fx)
        self.fx.assert_called_once()

    def test_reject_excess_initial_balance(self):
        self.api.balances.return_value = D("19"), D("19")
        with self.assertRaises(RuntimeError):
            configure_live_budget(self.api, self.state, self.fx)
        self.assertNotIn(KEY, self.state.data)

    def test_reject_existing_order(self):
        self.api.open_orders.return_value = [{}]
        with self.assertRaises(RuntimeError):
            configure_live_budget(self.api, self.state, self.fx)

    def test_reject_unfunded_or_partly_locked_wallet(self):
        for wallet, free in [("0", "0"), ("17.51", "10")]:
            self.api.balances.return_value = D(wallet), D(free)
            with self.assertRaises(RuntimeError):
                configure_live_budget(self.api, self.state, self.fx)

    def test_sizing_cannot_increase_after_balance_increase(self):
        configure_live_budget(self.api, self.state, self.fx)
        scale, free = sizing_cap(self.state, D("40"), D("40"))
        self.assertEqual(scale * D("40"), D("17.51"))
        self.assertEqual(free, D("17.51"))

    def test_losses_reduce_cap(self):
        configure_live_budget(self.api, self.state, self.fx)
        self.assertEqual(sizing_cap(self.state, D("12"), D("10")), (D(1), D("10")))

    def test_live_state_not_reusable_as_demo(self):
        configure_live_budget(self.api, self.state, self.fx)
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
