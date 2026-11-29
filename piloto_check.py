"""Diagnóstico do piloto KSL2 de R$ 100. Todas as chamadas privadas são GET."""
import os
import json
import sqlite3
from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from sys import exit

from demo_budget import initial_budget
from exchange_errors import ExchangeError
from live_budget import KEY, snapshot, reconcile
from preflight_ksl2 import ReadOnlyKraken
from strategy import BAR, indicators, select_entry


def permissions(api):
    result = api.request("GET", "/api/auth/v1/api-keys/v3/check", private=True)["permissions"]
    if result.get("general") != "FULL_ACCESS" or result.get("transfer") != "NO_ACCESS":
        raise ValueError("Permissões incompatíveis")


def saved_state():
    dbfile = Path(os.environ.get("KRYPTON_STATE_DIR", "var")).resolve() / "kraken" / "live.sqlite"
    if not dbfile.is_file():
        return {}
    with closing(sqlite3.connect(dbfile.as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("SELECT data FROM state WHERE id=1").fetchone()
    return json.loads(row[0]) if row else {}


def budget(api):
    state = saved_state()
    record = state.get(KEY)
    label = os.environ["KRYPTON_KRAKEN_LEDGER_ACCOUNT"]
    if record and (record["label"] != label or "pilot_brl_per_usd" not in record):
        raise ValueError("Estado e carteira do piloto incompatíveis")
    if api.position()[0] or api.open_orders():
        raise ValueError("Há posições ou ordens abertas")
    _, _, cash, funding, free, rows = snapshot(api, label, record)
    if not record:
        cap, _, date = initial_budget()
        if not (0 < cash <= cap and free >= cash and funding == 0):
            raise ValueError("Carteira inicial deve estar disponível e dentro de R$ 100")
        print(f"Primeiro início: limite USD {cap} pela cotação de {date}.")
    else:
        report, _ = reconcile(record, Decimal(state["peak"]), cash, funding, Decimal(0), cash+funding, rows)
        print(f"Resultado líquido acumulado USD {report['net_pnl_usd']}.")
    rules = api.filters()
    price = api.price()
    lot = max(Decimal(rules[k]["minQty"]) for k in ("LOT_SIZE", "MARKET_LOT_SIZE"))
    if max(lot*price, Decimal(rules["MIN_NOTIONAL"]["notional"])) > min(cash+funding, free)*Decimal("1.99"):
        raise ValueError("Margem insuficiente para o lote mínimo")
    print(f"Saldo USD {cash}. Margem livre USD {free}.")


def signal_feed(api):
    bar = api.now()//BAR*BAR
    candles, rates = api.market(bar)
    choice = select_entry(indicators(candles, rates), "KSL2")
    print(f"Candle de entrada {datetime.fromtimestamp(bar/1000, timezone.utc).isoformat()}, "
          f"sinal {choice[0] if choice else 'ausente'}.")


def main():
    key = os.getenv("KRYPTON_KRAKEN_LIVE_KEY")
    secret = os.getenv("KRYPTON_KRAKEN_LIVE_SECRET")
    if not key or not secret:
        print("Carregue as credenciais live localmente.")
        return 2
    api = ReadOnlyKraken("live", key, secret)
    errors = 0
    for name, check in [("Permissões da chave", permissions), ("Conta e alavancagem", lambda a:a.validate_account()),
                        ("Capital, extrato e ordens", budget), ("Dados de mercado", signal_feed)]:
        try:
            check(api)
        except Exception as exc:
            status = f" HTTP {exc.status}" if isinstance(exc, ExchangeError) else ""
            print(f"PENDENTE — {name} ({type(exc).__name__}{status})")
            errors += 1
        else:
            print(f"OK — {name}")
    print("Somente leitura. Nenhuma ordem enviada. A execução live requer --enable-live.")
    return int(bool(errors))


if __name__ == "__main__":
    exit(main())
