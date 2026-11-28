"""Initial allocation for the candidate KSL2 production runner."""
from decimal import Decimal as D
from demo_budget import initial_budget

KEY = "live_100_brl"

def configure_live_budget(api, state, budget_fn=initial_budget):
    if "demo_100_brl" in state.data:
        raise RuntimeError("Demo state cannot be used in production")
    if KEY in state.data:
        record = state.data[KEY]
        initial, cap = D(record["initial_usd"]), D(record["cap_usd"])
        if not initial.is_finite() or not cap.is_finite() or not D(0) < initial <= cap:
            raise RuntimeError("Invalid persistent live allocation")
        return
    if state.data["trade"] or state.data["seen"] or D(state.data["peak"]):
        raise RuntimeError("New dedicated live state required")
    if api.position()[0] or api.open_orders():
        raise RuntimeError("Dedicated live wallet must start flat with no orders")
    cap, rate, day = budget_fn()
    wallet, free = api.balances()
    if not all(x.is_finite() for x in (cap, wallet, free)) or not D(0) < wallet <= cap or free < wallet:
        raise RuntimeError("Live wallet must be fully available and within the R$100 initial cap")
    state.data[KEY] = {"initial_usd": str(wallet), "cap_usd": str(cap),
                       "brl_per_usd": str(rate), "fx_date": day}
    state.data["peak"] = str(wallet)
    state.save()
