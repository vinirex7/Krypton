"""Read-only production preflight for KSL2. Never sends or cancels orders."""
import os
from decimal import Decimal
from kraken_futures import KrakenClient, CONTRACT

D = Decimal

class ReadOnlyKraken(KrakenClient):
    def request(self, method, path, **kwargs):
        if method != "GET":
            raise RuntimeError("Preflight forbids non-GET requests")
        return super().request(method, path, **kwargs)

def check(api):
    permissions = api.request("GET", "/api/auth/v1/api-keys/v3/check",
                              private=True)["permissions"]
    if permissions.get("general") != "FULL_ACCESS" or permissions.get("transfer") != "NO_ACCESS":
        raise RuntimeError("Expected Full access trading and No access withdrawals")
    api.validate_account()
    rules = api.filters()
    price = api.price()
    wallet, free = api.balances()
    if api.position()[0] or api.open_orders():
        raise RuntimeError("Dedicated wallet must be flat with no open orders")
    lot = max(D(rules["LOT_SIZE"]["minQty"]), D(rules["MARKET_LOT_SIZE"]["minQty"]))
    notional = max(lot * price, D(rules["MIN_NOTIONAL"]["notional"]))
    usable = min(wallet, free)
    return {"contract": CONTRACT, "price_usd": price, "lot_btc": lot,
            "min_notional_usd": notional, "min_margin_2x_usd": notional / 2,
            "wallet_usd": wallet, "available_usd": free,
            "minimum_fits_available_margin": notional <= usable * D("1.99"),
            "wallet_funded": wallet > 0 and free > 0}

def main():
    key = os.environ.get("KRYPTON_KRAKEN_LIVE_KEY")
    secret = os.environ.get("KRYPTON_KRAKEN_LIVE_SECRET")
    if not key or not secret:
        raise SystemExit("Configure KRYPTON_KRAKEN_LIVE_KEY and KRYPTON_KRAKEN_LIVE_SECRET")
    try:
        report = check(ReadOnlyKraken("live", key, secret))
    except Exception as exc:
        # Do not print credentials or raw HTTP responses.
        raise SystemExit("Preflight failed: " + type(exc).__name__ + ". Check credentials, permissions, fixed 2x leverage, empty positions/orders and network.") from None
    print("Authentication and read-only preflight OK; no orders sent.")
    for k, v in report.items():
        print(f"{k}: {v}")
    print("This does not validate order execution or stops. KSL2 live requires --enable-live.")

if __name__ == "__main__":
    main()
