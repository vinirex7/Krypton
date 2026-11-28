import unittest
from decimal import Decimal as D
from unittest.mock import Mock
from live_budget import reconcile, snapshot, LOG_PATH, WALLETS_PATH

def row(kind, before, after, id=2, label="flex", asset="USD"):
    return {"info": kind, "old_balance": before, "new_balance": after,
            "id": id, "margin_account": label, "asset": asset}

class FlowTests(unittest.TestCase):
    def setUp(self):
        self.record = {"initial_usd": "100", "cash": "80", "units": "100",
                       "label": "flex", "last_amount": "0", "last_funding": "0",
                       "deposits_usd": "0", "withdrawals_usd": "0"}

    def calculate(self, cash, rows, amount="0", funding="0", equity=None):
        return reconcile(self.record, D("100"), D(cash), D(funding), D(amount),
                         D(cash if equity is None else equity), rows)

    def test_deposit_preserves_drawdown_and_return(self):
        r, p = self.calculate("180", [row("transfer", "80", "180")])
        self.assertEqual(p, D("225"))
        self.assertEqual(D(r["drawdown"]), D(".2"))
        self.assertEqual(D(r["return"]), D("-.2"))
        self.assertEqual(D(r["deposits_usd"]), D("100"))

    def test_withdrawal_preserves_drawdown_and_return(self):
        r, p = self.calculate("40", [row("withdrawal", "80", "40")])
        self.assertEqual(p, D("50"))
        self.assertEqual(D(r["drawdown"]), D(".2"))
        self.assertEqual(D(r["return"]), D("-.2"))
        self.assertEqual(D(r["withdrawals_usd"]), D("40"))

    def test_multiple_cash_flows(self):
        r, p = self.calculate("90", [row("transfer", "80", "180"),
                                     row("transfer", "180", "90", 3)])
        self.assertEqual(p, D("112.5"))
        self.assertEqual(D(r["return"]), D("-.2"))
        self.assertEqual(D(r["deposits_usd"]), D("100"))
        self.assertEqual(D(r["withdrawals_usd"]), D("90"))

    def test_funding_is_performance_not_deposit(self):
        r, p = self.calculate("85", [row("funding rate change", "80", "85")])
        self.assertEqual(p, D("100"))
        self.assertEqual(D(r["return"]), D("-.15"))
        self.assertEqual(D(r["deposits_usd"]), D(0))

    def test_trade_profit_updates_peak(self):
        r, p = self.calculate("120", [row("futures trade", "80", "120")])
        self.assertEqual(p, D("120"))
        self.assertEqual(D(r["return"]), D(".2"))

    def test_other_wallet_ignored(self):
        r, p = self.calculate("80", [row("deposit", "0", "200", label="cash")])
        self.assertEqual(p, D("100"))
        self.assertEqual(D(r["deposits_usd"]), D(0))

    def test_missing_event_blocks_accounting(self):
        with self.assertRaises(ValueError):
            self.calculate("180", [])
        with self.assertRaises(ValueError):
            self.calculate("180", [row("transfer", "81", "180")])

    def test_transfer_with_open_position_blocks(self):
        with self.assertRaises(ValueError):
            self.calculate("180", [row("transfer", "80", "180")], amount=".0001")

    def test_trade_and_transfer_same_interval_blocks(self):
        with self.assertRaises(ValueError):
            self.calculate("185", [row("transfer", "80", "180"),
                                    row("futures trade", "180", "185", 3)])

    def test_full_withdrawal_blocks(self):
        with self.assertRaises(ValueError):
            self.calculate("0", [row("withdrawal", "80", "0")])

    def test_unknown_and_non_usd_movement_block(self):
        for item in [row("unknown", "80", "81"), row("transfer", "0", "1", asset="BTC")]:
            with self.assertRaises(ValueError):
                self.calculate("81", [item])

class LedgerSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.initial_row = row("transfer", "0", "80", 1)
        self.last_row = row("transfer", "80", "180", 2)
        self.uid = "account"
        self.wallet = {"accounts": {"flex": {"type": "multiCollateralMarginAccount",
            "currencies": {"USD": {"quantity": "180"}}, "balanceValue": "180",
            "unrealizedFunding": "0", "availableMargin": "180"}}}

    def page(self, entries):
        return {"accountUid": self.uid, "logs": entries}

    def test_snapshot_initial_anchor(self):
        self.api.request.side_effect = [self.page([self.last_row]), self.wallet,
                                        self.page([self.last_row, self.initial_row]), self.page([self.last_row])]
        result = snapshot(self.api, "flex")
        self.assertEqual(result[:3], (self.uid, 2, D("180")))

    def test_snapshot_incremental_and_stable_cursor(self):
        self.api.request.side_effect = [self.page([self.last_row]), self.wallet,
                                        self.page([self.last_row]), self.page([self.last_row])]
        result = snapshot(self.api, "flex", {"account_uid": self.uid, "cursor": 1})
        self.assertEqual(result[-1], [self.last_row])
        self.assertEqual(self.api.request.call_args_list[2].kwargs["from"], 2)

    def test_snapshot_account_change_blocks(self):
        self.api.request.return_value = self.page([self.last_row])
        with self.assertRaises(ValueError):
            snapshot(self.api, "flex", {"account_uid": "another", "cursor": 1})

    def test_snapshot_ledger_race_blocks(self):
        self.api.request.side_effect = [self.page([self.last_row]), self.wallet,
                                        self.page([self.last_row]), self.page([row("deposit", "180", "181", 3)])]
        with self.assertRaises(ValueError):
            snapshot(self.api, "flex")

    def test_snapshot_non_usd_collateral_blocks(self):
        self.wallet["accounts"]["flex"]["currencies"]["BTC"] = {"quantity": ".1"}
        self.api.request.side_effect = [self.page([self.last_row]), self.wallet]
        with self.assertRaises(ValueError):
            snapshot(self.api, "flex")
