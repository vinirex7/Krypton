"""Run with python krypton.py signal|demo|live (Linux or macOS)."""
import argparse
import fcntl
from http.client import IncompleteRead
import hashlib
import json
import logging
import os
import signal
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.error import URLError

import pandas as pd

from binance_usdm import Client, SYMBOL
from demo_budget import configure_budget
from live_budget import KEY as LIVE_BUDGET, LEGACY_KEY, configure_live_budget, record_live_equity
from exchange_errors import ExchangeError
from kraken_futures import KrakenClient, CONTRACT
from strategy import BAR, D, quantity, due, select_entry, exits, floor_step, indicators

LOG = logging.getLogger("Krypton")
SHORT_PREFIXES = ("K1316-", "KSO1316-")
HEARTBEAT_SECONDS = 60


def num(x):
    return format(x, "f")


class State:
    def __init__(self, db):
        self.db = db
        db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        row = db.execute("SELECT data FROM state WHERE id=1").fetchone()
        self.data = json.loads(row[0]) if row else {"peak": "0", "seen": 0, "trade": None}

    def save(self):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (json.dumps(self.data),))


class Runner:
    def __init__(self, api, state, strategy="KSO1316"):
        self.strategy = strategy
        self.api = api
        self.state = state
        self.rules = api.filters()
        self.cached_bar = None

    def market(self, bar):
        if self.cached_bar != bar:
            bars, funding = self.api.market(bar)
            self.stats = indicators(bars, funding)
            self.bars = bars
            self.cached_bar = bar
        return self.bars, self.stats

    def flatten(self, amount, reason):
        LOG.warning("Decisão: enviar ordem de encerramento para %s BTC. Motivo: %s",
                    num(abs(amount)), reason)
        self.api.close_position(num(abs(amount)), long=amount > 0)

    def protect(self, trade, amount, sale, bar, orders):
        atr = D(trade["atr"])
        opened = trade["bar"]
        if due(trade["module"], opened, bar):
            # A reduce-only exit can fill even when its response never arrives.
            # Persist the consumed opening before sending it, including across restarts.
            if self.state.data.get("timed_exit_bar") != bar:
                self.state.data["timed_exit_bar"] = bar
                self.state.save()
            return self.flatten(amount, "prazo da posição atingido")
        stop, target = exits(trade["module"], sale, atr)
        # Install the initial exchange stop before fetching indicator history on restart.
        owned = [o for o in orders if o["clientAlgoId"].startswith(trade["id"]+"-")]
        stops = [o for o in owned if o["orderType"] == "STOP_MARKET"]
        if trade["module"] == "squeeze" and bar > opened and stops:
            bars, stats = self.market(bar)
            since = pd.to_datetime(opened, unit="ms", utc=True)
            if since < bars.index[0]:
                raise RuntimeError("Position predates available candles; inspect the resting stop")
            low = D(str(bars.low.loc[since:].min()))
            stop, _ = exits("squeeze", sale, atr, low, D(str(stats.atr.iloc[-1])))
        tick = D(self.rules["PRICE_FILTER"]["tickSize"])
        # Round short stop toward entry and take-profit down to the next valid tick.
        stop = -floor_step(-stop, tick) if amount > 0 else floor_step(stop, tick)
        if target is not None:
            target = floor_step(target, tick)
        desired = [("STOP_MARKET", stop, "s")]
        if target is not None:
            desired.append(("TAKE_PROFIT_MARKET", target, "t"))
        for kind, level, suffix in desired:
            existing = [o for o in owned if o["orderType"] == kind]
            matched = [o for o in existing if D(o["triggerPrice"]) == level
                       and (o.get("closePosition") in ("true", True) or D(o["quantity"]) == abs(amount))]
            live_candidate = LIVE_BUDGET in self.state.data
            if live_candidate:
                side = "SELL" if amount > 0 else "BUY"
                matched = [o for o in matched if o.get("side") == side]
            if not matched:
                # Keep the old protection until the exchange accepts its replacement.
                try:
                    token = hashlib.sha256(f"{bar}:{kind}:{level}:{amount}".encode()).hexdigest()[:10]
                    client_id = f"{trade['id']}-{suffix}{token}"
                    self.api.protect_position(kind, num(level), client_id,
                                           num(abs(amount)), close_all=trade["module"] != "squeeze", long=amount > 0)
                    if live_candidate:
                        # Require the accepted order to appear in the exchange's reduce-only order snapshot.
                        confirmed = [o for o in self.api.protections()
                                     if o["clientAlgoId"] == client_id and o["orderType"] == kind
                                     and o.get("side") == side and D(o["triggerPrice"]) == level
                                     and D(o["quantity"]) == abs(amount)]
                        if not confirmed:
                            raise RuntimeError("New protective order not independently confirmed")
                    LOG.info("Proteção %s a %s para %s BTC (%s)",
                             "stop" if kind == "STOP_MARKET" else "alvo",
                             num(level), num(abs(amount)),
                             "confirmada na corretora" if live_candidate else "solicitação aceita")
                except (PROTECTION_ERRORS + (RuntimeError,)) as exc:
                    adequate = existing
                    if live_candidate:
                        adequate = [o for o in existing if o.get("side") == side
                                    and D(o["quantity"]) == abs(amount)]
                    if (isinstance(exc, ExchangeError) and exc.crossed) or (kind == "STOP_MARKET" and not adequate):
                        self.flatten(amount, "gatilho ultrapassado ou stop inicial sem confirmação")
                    if live_candidate and isinstance(exc, RuntimeError):
                        # A deferred cycle reconciles the actual position before any new entry.
                        raise ValueError("Protective order verification deferred") from exc
                    raise
            for old in existing:
                if not matched or old["algoId"] != matched[0]["algoId"]:
                    self.api.cancel(old)

    def record_equity(self, amount, sale, bar):
        if LIVE_BUDGET in self.state.data:
            return record_live_equity(self.api, self.state, amount, sale, bar)
        wallet, available = self.api.balances()
        if "demo_100_brl" in self.state.data:
            # Use only the allocated cash plus this dedicated wallet's P&L.
            wallet -= D(self.state.data["demo_100_brl"]["reserve_usd"])
            available = min(wallet, available)
        equity = wallet + amount * (self.api.bar_open(bar)-sale)
        peak = max(D(self.state.data["peak"]), equity)
        if equity <= 0:
            raise RuntimeError("Positive futures equity required")
        self.state.data["peak"] = num(peak)
        return equity, peak, available

    def tick(self):
        now = self.api.now()
        bar = now // BAR * BAR
        state = self.state.data
        trade = state["trade"]
        amount, sale = self.api.position()
        prefixes = SHORT_PREFIXES if self.strategy == "KSO1316" else (self.strategy + "-",)
        if trade and not trade["id"].startswith(prefixes):
            raise RuntimeError("Resume active trade with its original strategy")
        if amount and (not trade or (amount > 0) != (trade["module"] == "long_breakout")):
            raise RuntimeError("Unexpected BTC position; reconcile the dedicated account")
        orders = self.api.protections()
        if any(not o["clientAlgoId"].startswith(prefixes) or
               (trade and not o["clientAlgoId"].startswith(trade["id"]+"-")) or
               (amount and o.get("side", "SELL" if amount > 0 else "BUY") != ("SELL" if amount > 0 else "BUY"))
               for o in orders):
            raise RuntimeError("Unexpected BTC conditional order")
        if trade and not trade["confirmed"]:
            if amount and LIVE_BUDGET in state:
                if abs(amount) > D(trade["qty"]):
                    raise RuntimeError("Unexpected quantity while reconciling entry")
                self.protect(trade, amount, sale, bar, orders)
                # Refresh snapshots before reconciling order history; protection may have fired.
                amount, sale = self.api.position()
                orders = self.api.protections()
            # Query the original order after crashes or ambiguous network responses.
            if amount and not orders:
                if abs(amount) > D(trade["qty"]):
                    raise RuntimeError("Unexpected quantity while reconciling entry")
                # Protect the observed fill even if the order-history service is lagging.
                self.protect(trade, amount, sale, bar, orders)
                return
            order = self.api.entry_status(trade["id"])
            if order["status"] in ("NEW", "PARTIALLY_FILLED"):
                if amount:
                    self.protect(trade, amount, sale, bar, orders)
                return
            filled = D(order["executedQty"])
            if filled and not amount:
                # If a native protection closed the short after a partial fill, verify
                # via the order history before manually clearing a pending intent.
                if now-trade["bar"] < 60_000:
                    return
                raise RuntimeError("Entry filled but position absent during reconciliation")
            if filled:
                trade["qty"] = num(filled)
            trade["confirmed"] = bool(filled)
            self.state.save()
            if filled:
                LOG.info("Entrada %s confirmada após conciliação: %s BTC", trade["id"], num(filled))
        if amount:
            if abs(amount) != D(trade["qty"]) and trade["confirmed"]:
                if 0 < abs(amount) < D(trade["qty"]) and isinstance(self.api, KrakenClient):
                    # A market exit is IOC on Kraken. Finish reducing a partially closed short.
                    self.flatten(amount, "quantidade restante após redução parcial")
                    return
                raise RuntimeError("Unexpected BTC quantity; reconcile the dedicated account")
            self.protect(trade, amount, sale, bar, orders)
            if state["seen"] != bar:
                self.record_equity(amount, sale, bar)
                state["seen"] = bar
                self.state.save()
                if state.get("timed_exit_bar") != bar:
                    LOG.info("Decisão: manter posição de %s BTC nesta vela", num(abs(amount)))
            return
        if trade and trade["confirmed"] and now-trade["bar"] < 60_000 and not amount:
            # Position snapshots may lag a successful fill. Keep the native protection in place.
            return
        if trade or orders:
            for order in orders:
                self.api.cancel(order)
            state["trade"] = None
            self.state.save()
            if trade and trade["confirmed"]:
                LOG.info("Posição %s encerrada. Corretora indica saldo de posição zero.", trade["id"])
        if state["seen"] == bar:
            return
        equity, peak, available = self.record_equity(amount, sale, bar)
        timed_exit = state.get("timed_exit_bar") == bar
        if timed_exit or now-bar > 30_000:
            state["seen"] = bar
            self.state.save()
            LOG.info("Decisão: pular entrada nesta vela (%s)",
                     "saída por prazo nesta vela" if timed_exit else "janela de entrada encerrada")
            return
        _, stats = self.market(bar)
        choice = select_entry(stats, self.strategy)
        if not choice:
            state["seen"] = bar
            self.state.save()
            LOG.info("Decisão: sem sinal de entrada nesta vela")
            return
        module, atr = choice
        if self.api.open_orders():
            raise RuntimeError("Unexpected BTC open order")
        price = self.api.price()
        long = module == "long_breakout"
        size = quantity(equity, peak, price, atr, D(".01") if long else D(".03"))
        # Cap by available margin and reserve execution fees.
        market = self.rules["MARKET_LOT_SIZE"]
        lot = self.rules["LOT_SIZE"]
        step = max(D(market["stepSize"]), D(lot["stepSize"]))
        size = floor_step(min(size, available*D("1.99")/price, D(market["maxQty"]), D(lot["maxQty"])), step)
        state["seen"] = bar
        too_small = (size < max(D(market["minQty"]), D(lot["minQty"])) or
                     size*price < D(self.rules["MIN_NOTIONAL"]["notional"]))
        direction = "LONG" if long else "SHORT"
        if too_small or self.api.now() - bar > 30_000:
            self.state.save()
            LOG.info("Decisão: pular sinal %s (%s). Motivo: %s", direction, module,
                     "ordem abaixo do mínimo" if too_small else "janela de entrada encerrada")
            return
        trade = {"id": (self.strategy + ("-L-" if long else "-") + str(bar)), "module": module, "atr": num(atr), "bar": bar,
                 "qty": num(size), "confirmed": False}
        state["trade"] = trade
        self.state.save()
        LOG.info("Decisão: enviar entrada %s de %s BTC (%s)", direction, num(size), module)
        try:
            order = self.api.open_position(num(size), trade["id"], long=long)
        except ExchangeError as exc:
            if exc.rejected:
                state["trade"] = None  # Explicit rejection. Keep this bar consumed.
                self.state.save()
                LOG.warning("Entrada %s rejeitada pela corretora", trade["id"])
            raise
        if order["status"] == "FILLED":
            trade["qty"] = order["executedQty"]
            trade["confirmed"] = True
            self.state.save()
            LOG.info("Entrada %s executada: %s BTC a %s",
                     trade["id"], order["executedQty"], order["avgPrice"])
            self.protect(trade, (1 if long else -1)*D(order["executedQty"]), D(order["avgPrice"]), bar, [])
        else:
            LOG.info("Entrada %s aguardando conciliação. Estado informado: %s",
                     trade["id"], order["status"])


def startup(api, state, strategy="KSO1316", demo_100_brl=False, live_100_brl=False):
    api.now()
    api.validate_account()
    if live_100_brl:
        if demo_100_brl or strategy != "KSL2" or not isinstance(api, KrakenClient):
            raise RuntimeError("Live budget requires Kraken KSL2")
        permissions = api.request("GET", "/api/auth/v1/api-keys/v3/check",
                                  private=True)["permissions"]
        if permissions.get("general") != "FULL_ACCESS" or permissions.get("transfer") != "NO_ACCESS":
            raise RuntimeError("KSL2 live requires Full Access trading and No Access withdrawals")
        configure_live_budget(api, state, pilot=True)
        # Verify closed reference candles before entering the polling loop.
        # Startup never submits an order.
        api.market(api.now() // BAR * BAR)
    elif LIVE_BUDGET in state.data or LEGACY_KEY in state.data:
        raise RuntimeError("Production allocation cannot be reused in another mode")
    elif demo_100_brl:
        configure_budget(api, state)
    elif "demo_100_brl" in state.data:
        raise RuntimeError("Estado reservado ao teste KSL2 de R$ 100")
    return Runner(api, state, strategy)


NETWORK_ERRORS = (URLError, TimeoutError, ConnectionError, IncompleteRead)
PROTECTION_ERRORS = NETWORK_ERRORS + (ExchangeError,)
CYCLE_ERRORS = PROTECTION_ERRORS + (ValueError,)


def reconnect(api, state, strategy="KSO1316", demo_100_brl=False, live_100_brl=False):
    while True:
        try:
            return startup(api, state, strategy, demo_100_brl, live_100_brl)
        except NETWORK_ERRORS as exc:
            LOG.warning("Waiting for exchange: %s", exc)
        except ExchangeError as exc:
            if exc.status < 500 and exc.status not in (418, 429):
                raise
            LOG.warning("Exchange unavailable: %s", exc)
        time.sleep(15)


def run_cycles(runner):
    last_heartbeat = None
    previous_end = None
    failure_started = None
    while True:
        started = time.time()
        if previous_end is not None and started - previous_end >= 15:
            LOG.warning("Intervalo de %.1fs entre ciclos. Confira o repouso ou uma pausa do sistema.",
                        started - previous_end)
        try:
            runner.tick()
        except CYCLE_ERRORS as exc:
            previous_end = time.time()
            if failure_started is None:
                failure_started = started
            request = getattr(exc, "exchange_request", "etapa interna ou API sem identificação")
            LOG.error("Ciclo adiado após %.1fs. %s. %s", previous_end - started, request, exc)
        else:
            previous_end = time.time()
            duration = previous_end - started
            if duration >= 15:
                LOG.warning("Ciclo demorado. A verificação levou %.1fs.", duration)
            now = time.monotonic()
            if failure_started is not None:
                LOG.info("Krypton rodando. Ciclo concluído após falha. Intervalo de recuperação %.1fs.",
                         previous_end - failure_started)
                last_heartbeat = now
                failure_started = None
            elif last_heartbeat is None or now - last_heartbeat >= HEARTBEAT_SECONDS:
                LOG.info("Krypton rodando. Ciclo concluído em %.1fs.", duration)
                last_heartbeat = now
        time.sleep(3)



def stop_on_sigterm(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["signal","demo","live"], default="signal", nargs="?")
    parser.add_argument("--exchange", choices=["binance", "kraken"], default="binance")
    parser.add_argument("--strategy", choices=["KSO1316", "KSL1", "KSL2"], default="KSO1316")
    parser.add_argument("--enable-live", action="store_true",
                        help="Autoriza KSL2 live na Kraken, sujeita às verificações da conta")
    args = parser.parse_args()
    pilot_live = args.mode == "live" and args.exchange == "kraken" and args.strategy == "KSL2"
    if args.enable_live and not pilot_live:
        parser.error("--enable-live exige live --exchange kraken --strategy KSL2")
    if args.strategy != "KSO1316" and args.mode == "live" and not (pilot_live and args.enable_live):
        parser.error("KSL2 live exige Kraken e --enable-live. KSL1 está disponível em signal/demo.")
    kraken = args.exchange == "kraken"
    client = KrakenClient if kraken else Client
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mode == "signal":
        api = client("signal")
        if kraken:
            api.filters()
        bar = api.now() // BAR * BAR
        bars, funding = api.market(bar)
        print(CONTRACT if kraken else SYMBOL, pd.to_datetime(bar, unit="ms", utc=True), select_entry(indicators(bars, funding), args.strategy))
        return
    prefix = ("KRYPTON_KRAKEN_" if kraken else "KRYPTON_") + args.mode.upper()
    key, secret = os.environ.get(prefix+"_KEY"), os.environ.get(prefix+"_SECRET")
    if not key or not secret:
        parser.error(f"Configure {prefix}_KEY e {prefix}_SECRET no ambiente local")
    api = client(args.mode, key, secret)
    root = Path(os.environ.get("KRYPTON_STATE_DIR", "var")).resolve()
    if kraken:
        root = root / "kraken"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    # One persistent state per dedicated account and environment, preserved on key rotation.
    LOG.info("Krypton iniciando (%s, %s, %s)", args.mode, args.exchange, args.strategy)
    try:
        with (root/(args.mode+".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(sqlite3.connect(root/(args.mode+".sqlite"))) as db:
                runner = reconnect(api, State(db), args.strategy,
                                   kraken and args.mode == "demo" and args.strategy == "KSL2",
                                   live_100_brl=pilot_live)
                LOG.info("Inicialização concluída. Monitorando o próximo ciclo.")
                run_cycles(runner)
    except (KeyboardInterrupt, SystemExit):
        LOG.info("Krypton encerrado por solicitação de parada.")
        raise
    except Exception as exc:
        LOG.error("Krypton encerrado por erro: %s", exc)
        raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    main()
