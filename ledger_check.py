"""Read-only check: identify the USD derivatives account-log label. No orders."""
import os
from preflight_ksl2 import ReadOnlyKraken
from live_budget import LOG_PATH, WALLETS_PATH, snapshot

def main():
    key = os.environ.get("KRYPTON_KRAKEN_LIVE_KEY")
    secret = os.environ.get("KRYPTON_KRAKEN_LIVE_SECRET")
    if not key or not secret:
        raise SystemExit("Load production API credentials locally")
    api = ReadOnlyKraken("live", key, secret)
    try:
        flex = api.request("GET", WALLETS_PATH, private=True)["accounts"]["flex"]
        print("Collateral quantities:", {k: str(v["quantity"]) for k, v in flex["currencies"].items()})
        page = api.request("GET", LOG_PATH, private=True, sort="desc", count=500)
        latest = {}
        for row in sorted(page["logs"], key=lambda r: int(r["id"]), reverse=True):
            if row["asset"].upper() == "USD":
                latest.setdefault(row["margin_account"], row["new_balance"])
        print("Latest USD ledger balances by wallet label:", latest)
        label = os.environ.get("KRYPTON_KRAKEN_LEDGER_ACCOUNT", "").strip()
        if label:
            _, cursor, cash, funding, available, _ = snapshot(api, label)
            print("USD ledger anchor OK:", "cursor", cursor, "cash", cash,
                  "funding", funding, "available", available)
        else:
            print("Identify the derivatives wallet label before enabling accounting.")
    except Exception as exc:
        raise SystemExit("Ledger check failed: " + type(exc).__name__ + ": " + str(exc)) from None
    print("No orders or transfers sent. LIVE remains locked.")

if __name__ == "__main__":
    main()
