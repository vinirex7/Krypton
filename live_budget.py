"""USD wallet accounting for KSL2, with an optional first-start pilot limit."""
import os
from decimal import Decimal as D

KEY = "live_capital"
LEGACY_KEY = "live_100_brl"
LOG_PATH = "/api/history/v3/account-log"
WALLETS_PATH = "/derivatives/api/v3/accounts"
FLOWS = {"deposit", "withdrawal", "transfer", "admin transfer", "subaccount transfer",
         "cross-exchange transfer", "cross-exchange transfer failed"}
OPERATING = {"futures trade", "funding rate change", "settlement",
             "futures partial liquidation", "futures liquidation", "futures assignment",
             "futures assignor", "futures assignee", "futures_unwind",
             "futures unwind bankrupt", "futures unwind counterparty", "covered liquidation",
             "fee credit", "kfee applied", "transfers fee", "futures tax withheld",
             "futures tax refund", "funding rate payment - cashflow"}

def decimal(value):
    result = D(str(value))
    if not result.is_finite():
        raise ValueError("Nonfinite wallet/ledger value")
    return result

def head(api):
    page = api.request("GET", LOG_PATH, private=True, sort="desc", count=1)
    uid = page["accountUid"]
    logs = page["logs"]
    if not uid or len(logs) > 1:
        raise ValueError("Unexpected account log header")
    cursor = int(logs[0]["id"]) if logs else 0
    return uid, cursor

def snapshot(api, label, previous=None):
    """Read a stable ledger boundary and reconcile USD-only collateral. No writes."""
    uid, cursor = head(api)
    if previous is not None and (uid != previous["account_uid"] or cursor < previous["cursor"]):
        raise ValueError("Ledger account changed or cursor regressed")
    flex = api.request("GET", WALLETS_PATH, private=True)["accounts"]["flex"]
    if flex["type"] != "multiCollateralMarginAccount":
        raise ValueError("Unexpected derivatives wallet")
    currencies = flex["currencies"]
    if any(decimal(v["quantity"]) != 0 for k, v in currencies.items() if k.upper() != "USD"):
        raise ValueError("KSL2 accounting currently requires USD-only collateral")
    cash = decimal(currencies.get("USD", {}).get("quantity", 0))
    funding = decimal(flex["unrealizedFunding"])
    free = decimal(flex["availableMargin"])
    if abs(cash - decimal(flex["balanceValue"])) > D(".01"):
        raise ValueError("USD quantity and wallet value do not reconcile")
    rows = []
    if previous is None:
        page = api.request("GET", LOG_PATH, private=True, sort="desc", count=500, to=cursor)
        if page["accountUid"] != uid:
            raise ValueError("Ledger account changed")
        rows = [r for r in page["logs"] if r["margin_account"] == label and r["asset"].upper() == "USD"]
        if not rows or decimal(max(rows, key=lambda r: int(r["id"]))["new_balance"]) != cash:
            raise ValueError("Cannot anchor selected USD ledger label to current wallet balance")
        rows = []
    else:
        start = previous["cursor"] + 1
        while start <= cursor:
            page = api.request("GET", LOG_PATH, private=True, sort="asc", count=500,
                               **{"from": start, "to": cursor})
            part = page["logs"]
            ids = [int(r["id"]) for r in part]
            if (page["accountUid"] != uid or not ids or ids != sorted(set(ids))
                    or ids[0] < start or ids[-1] > cursor):
                raise ValueError("Incomplete or invalid account ledger page")
            rows.extend(part)
            start = ids[-1] + 1
    if head(api) != (uid, cursor):
        raise ValueError("Ledger changed during wallet snapshot; retry")
    return uid, cursor, cash, funding, free, rows

def configure_live_budget(api, state, pilot=False):
    if "demo_100_brl" in state.data or LEGACY_KEY in state.data:
        raise RuntimeError("Old allocation requires reviewed migration; do not reset history")
    if KEY in state.data:
        record = state.data[KEY]
        if decimal(record["initial_usd"]) <= 0 or decimal(record["units"]) <= 0:
            raise RuntimeError("Invalid persistent live allocation")
        if pilot and "pilot_brl_per_usd" not in record:
            raise RuntimeError("Existing state has no pilot allocation; do not reset it")
        if "pilot_max_usd" in record:
            # Only the old sizing ceiling is obsolete. Keep the ledger cursor,
            # units, cumulative flows, initial capital and high-water mark.
            del record["pilot_max_usd"]
            state.save()
        return
    if state.data["trade"] or state.data["seen"] or D(state.data["peak"]):
        raise RuntimeError("New dedicated live state required")
    if api.position()[0] or api.open_orders():
        raise RuntimeError("Dedicated live wallet must start flat with no orders")
    label = os.environ.get("KRYPTON_KRAKEN_LEDGER_ACCOUNT", "").strip()
    if not label:
        raise RuntimeError("Identify the USD derivatives ledger label using ledger_check.py")
    uid, cursor, cash, funding, free, _ = snapshot(api, label)
    if cash <= 0 or funding != 0 or free < cash:
        raise RuntimeError("Start with a positive fully available USD wallet")
    if api.position()[0] or api.open_orders():
        raise RuntimeError("Account changed during initial snapshot")
    pilot_settings = {}
    if pilot:
        from demo_budget import initial_budget
        cap, rate, date = initial_budget()
        if cash > cap:
            raise RuntimeError("Dedicated USD wallet exceeds the initial BRL 100 pilot budget")
        pilot_settings = {"pilot_brl_per_usd": str(rate), "pilot_fx_date": date}
    state.data[KEY] = {**pilot_settings, "initial_usd": str(cash), "account_uid": uid, "label": label,
                       "cursor": cursor, "cash": str(cash), "units": str(cash),
                       "last_amount": "0", "last_funding": "0",
                       "deposits_usd": "0", "withdrawals_usd": "0",
                       "equity_usd": str(cash), "net_pnl_usd": "0", "return": "0", "drawdown": "0"}
    state.data["peak"] = str(cash)
    state.save()

def reconcile(record, peak, cash, funding, amount, equity, rows):
    """Unitize verified cash flows. Ambiguous intraposition transfers fail closed."""
    updated = dict(record)
    running = decimal(record["cash"])
    units = decimal(record["units"])
    deposits, withdrawals = decimal(record["deposits_usd"]), decimal(record["withdrawals_usd"])
    selected = []
    for row in rows:
        if row["margin_account"] != record["label"]:
            continue
        before, after = decimal(row["old_balance"]), decimal(row["new_balance"])
        if row["asset"].upper() != "USD":
            if before != after:
                raise ValueError("Non-USD ledger movement requires reconciliation")
            continue
        if before != running:
            raise ValueError("USD ledger balance chain is incomplete")
        running = after
        kind = row["info"]
        if kind not in FLOWS | OPERATING:
            raise ValueError("Unsupported USD ledger event; reconcile before new entries")
        if kind in FLOWS and any(decimal(row.get(field) or 0) != 0 for field in
                                  ("fee", "liquidation_fee", "realized_pnl", "realized_funding")):
            raise ValueError("Transfer includes operational amounts; reconcile before new entries")
        selected.append((kind, before, after))
    if running != cash:
        raise ValueError("USD ledger and wallet disagree; defer new entries")
    flows = any(kind in FLOWS and before != after for kind, before, after in selected)
    if flows:
        if (decimal(record["last_amount"]) != 0 or amount != 0
                or decimal(record["last_funding"]) != 0 or funding != 0
                or any(kind not in FLOWS for kind, _, _ in selected)):
            raise ValueError("Cash flow overlaps trading/funding; review equity at transfer time before new entries")
        for kind, before, after in selected:
            if before == after:
                continue
            if before <= 0 or after <= 0:
                raise ValueError("Full withdrawal or nonpositive equity requires reviewed restart")
            delta = after - before
            deposits += max(delta, D(0))
            withdrawals += max(-delta, D(0))
            factor = after / before
            units *= factor
            peak = max(peak, before) * factor
    if equity <= 0 or units <= 0:
        raise ValueError("Positive equity and units required")
    peak = max(peak, equity)
    updated.update(cash=str(cash), units=str(units), last_amount=str(amount),
                   last_funding=str(funding), deposits_usd=str(deposits),
                   withdrawals_usd=str(withdrawals), equity_usd=str(equity),
                   net_pnl_usd=str(equity - decimal(record["initial_usd"]) - deposits + withdrawals),
                   **{"return": str(equity / units - 1), "drawdown": str(1 - equity / peak)})
    return updated, peak

def record_live_equity(api, state, amount, sale, bar):
    record = state.data[KEY]
    _, cursor, cash, funding, available, rows = snapshot(api, record["label"], record)
    equity = cash + funding + amount * (api.bar_open(bar) - sale) if amount else cash + funding
    updated, peak = reconcile(record, decimal(state.data["peak"]), cash, funding, amount, equity, rows)
    updated["cursor"] = cursor
    state.data[KEY] = updated
    state.data["peak"] = str(peak)
    state.save()
    return equity, peak, available
