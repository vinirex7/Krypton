import sqlite3
from decimal import Decimal as D
from unittest import TestCase
from unittest.mock import Mock, patch

from krypton import State
from live_budget import KEY, configure_live_budget, record_live_equity


class PilotLimit(TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.db = db
        self.state = State(db)
        self.api = Mock()
        self.api.position.return_value = (0, 0)
        self.api.open_orders.return_value = []
        env = patch.dict("os.environ", {"KRYPTON_KRAKEN_LEDGER_ACCOUNT": "flex"})
        env.start()
        self.addCleanup(env.stop)

    @patch("demo_budget.initial_budget", return_value=(D("18"), D("5.55"), "2026-11-27"))
    @patch("live_budget.snapshot")
    def test_dynamic_equity_flows_and_restart(self, snap, fx):
        snap.return_value = ("uid", 1, D("20"), D(0), D("20"), [])
        with self.assertRaises(RuntimeError):
            configure_live_budget(self.api, self.state, pilot=True)
        self.assertNotIn(KEY, self.state.data)
        snap.return_value = ("uid", 1, D("17"), D(0), D("17"), [])
        configure_live_budget(self.api, self.state, pilot=True)
        snap.return_value = ("uid", 2, D("21"), D(0), D("21"), [
            {"margin_account":"flex","asset":"USD","old_balance":"17","new_balance":"21","info":"futures trade"}])
        equity, peak, available = record_live_equity(self.api, self.state, 0, 0, 0)
        self.assertEqual((equity, peak, available), (21,21,21))
        # Emulate a first-version pilot already carrying a return and a prior cursor.
        self.state.data[KEY]["pilot_max_usd"] = "17"
        self.state.save()
        self.state = State(self.db)
        configure_live_budget(self.api, self.state, pilot=True)
        self.assertNotIn("pilot_max_usd", self.state.data[KEY])
        self.assertEqual(self.state.data[KEY]["cursor"], 2)
        self.assertEqual(self.state.data[KEY]["net_pnl_usd"], "4")
        self.assertEqual(fx.call_count, 2)  # refused first start and successful first start only
        for cursor, kind, old, new, pnl in [
            (3,"deposit",21,42,4), (4,"withdrawal",42,32,4),
            (5,"futures trade",32,28,0), (6,"funding rate change",28,27,-1)]:
            prior = self.state.data[KEY].copy()
            snap.return_value = ("uid", cursor, D(new), D(0), D(new), [
                {"margin_account":"flex", "asset":"USD", "info":kind, "old_balance":old, "new_balance":new}])
            equity, peak, free = record_live_equity(self.api, self.state, 0, 0, 0)
            report = State(self.db).data[KEY]
            self.assertEqual(equity, new)
            self.assertEqual(D(report["net_pnl_usd"]), pnl)
            if kind in ("deposit", "withdrawal"):
                self.assertAlmostEqual(D(report["return"]), D(prior["return"]))
                self.assertAlmostEqual(D(report["drawdown"]), D(prior["drawdown"]))
        self.assertEqual(D(report["deposits_usd"]), 21)
        self.assertEqual(D(report["withdrawals_usd"]), 10)
        snap.return_value = ("uid", 6, D(27), D(0), D(27), [])
        record_live_equity(self.api, self.state, 0, 0, 0)
        self.assertEqual(State(self.db).data[KEY], report)

    def test_mixed_transfer_fee_does_not_advance_cursor(self):
        from live_budget import reconcile
        record = {"cash":"17", "initial_usd":"17", "units":"17", "label":"flex",
                  "deposits_usd":"0", "withdrawals_usd":"0", "cursor":2}
        row = {"margin_account":"flex","asset":"USD","info":"transfer",
               "old_balance":"17","new_balance":"20","fee":"0.2"}
        with self.assertRaisesRegex(ValueError,"operational amounts"):
            reconcile(record,D(17),D(20),D(0),D(0),D(20),[row])
        self.assertEqual(record["cursor"], 2)
