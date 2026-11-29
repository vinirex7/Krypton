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
        self.state = State(db)
        self.api = Mock()
        self.api.position.return_value = (0, 0)
        self.api.open_orders.return_value = []
        env = patch.dict("os.environ", {"KRYPTON_KRAKEN_LEDGER_ACCOUNT": "flex"})
        env.start()
        self.addCleanup(env.stop)

    @patch("demo_budget.initial_budget", return_value=(D("18"), D("5.55"), "2026-11-27"))
    @patch("live_budget.snapshot")
    def test_cap_at_init_and_after_profit(self, snap, fx):
        snap.return_value = ("uid", 1, D("20"), D(0), D("20"), [])
        with self.assertRaises(RuntimeError):
            configure_live_budget(self.api, self.state, pilot=True)
        self.assertNotIn(KEY, self.state.data)
        snap.return_value = ("uid", 1, D("17"), D(0), D("17"), [])
        configure_live_budget(self.api, self.state, pilot=True)
        snap.return_value = ("uid", 2, D("21"), D(0), D("21"), [
            {"margin_account":"flex","asset":"USD","old_balance":"17","new_balance":"21","info":"futures trade"}])
        equity, peak, available = record_live_equity(self.api, self.state, 0, 0, 0)
        self.assertEqual((equity, peak, available), (17,17,17))
