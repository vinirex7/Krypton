import unittest
from decimal import Decimal as D
from unittest.mock import Mock
from preflight_ksl2 import ReadOnlyKraken, check

class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.api.request.return_value = {"permissions": {"general": "FULL_ACCESS", "transfer": "NO_ACCESS"}}
        lot = {"minQty": D(".0001")}
        self.api.filters.return_value = {"LOT_SIZE": lot, "MARKET_LOT_SIZE": lot, "MIN_NOTIONAL": {"notional": 0}}
        self.api.price.return_value = D("100000")
        self.api.balances.return_value = D("18"), D("18")
        self.api.position.return_value = D(0), D(0)
        self.api.open_orders.return_value = []
        self.budget = lambda: (D("18"), D("5.55"), "2026-11-28")

    def test_minimum_and_cap(self):
        r = check(self.api, self.budget)
        self.assertEqual(r["min_notional_usd"], D("10"))
        self.assertEqual(r["min_margin_2x_usd"], D("5"))
        self.assertTrue(r["wallet_within_initial_cap"])
        self.assertTrue(r["minimum_fits_available_margin"])

    def test_overfunding_is_reported(self):
        self.api.balances.return_value = D("100"), D("100")
        self.assertFalse(check(self.api, self.budget)["wallet_within_initial_cap"])

    def test_unfunded_wallet_is_reported(self):
        self.api.balances.return_value = D(0), D(0)
        r = check(self.api, self.budget)
        self.assertFalse(r["wallet_funded"])
        self.assertFalse(r["minimum_fits_available_margin"])

    def test_withdrawal_permission_rejected(self):
        self.api.request.return_value["permissions"]["transfer"] = "FULL_ACCESS"
        with self.assertRaises(RuntimeError):
            check(self.api, self.budget)

    def test_existing_order_rejected(self):
        self.api.open_orders.return_value = [{}]
        with self.assertRaises(RuntimeError):
            check(self.api, self.budget)

    def test_write_request_blocked(self):
        api = ReadOnlyKraken("live")
        with self.assertRaises(RuntimeError):
            api.request("POST", "/derivatives/api/v3/sendorder")
