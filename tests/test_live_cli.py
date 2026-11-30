import sqlite3
import unittest
from unittest.mock import Mock, patch

from exchange_errors import ExchangeError
from kraken_futures import KrakenClient
from krypton import State, main, reconnect, run_cycles, startup


class LiveCLI(unittest.TestCase):
    @patch("krypton.startup")
    def test_reconnect_passes_live_mode(self, start):
        reconnect(Mock(), Mock(), "KSL2", live_100_brl=True)
        self.assertEqual(start.call_args.args[2:], ("KSL2", False, True))

    def test_refused_permissions_cannot_allocate_or_send_orders(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        api = Mock(spec=KrakenClient)
        api.request.side_effect = ExchangeError("Forbidden", 403, "Forbidden")
        with patch("krypton.configure_live_budget") as allocate:
            with self.assertRaises(ExchangeError):
                startup(api, State(db), "KSL2", live_100_brl=True)
        allocate.assert_not_called()
        api.open_position.assert_not_called()

    def test_explicit_flag_wires_cli_to_live_accounting(self):
        with patch("sys.argv", ["krypton.py", "live", "--exchange", "kraken",
                               "--strategy", "KSL2", "--enable-live"]), \
             patch.dict("os.environ", {"KRYPTON_KRAKEN_LIVE_KEY":"local-key",
                                       "KRYPTON_KRAKEN_LIVE_SECRET":"local-secret"}), \
             patch("krypton.Path") as paths, patch("krypton.sqlite3.connect") as connect, \
             patch("krypton.State"), patch("krypton.reconnect", side_effect=RuntimeError("reached-live")) as start, \
             patch("krypton.fcntl.flock"), self.assertLogs("Krypton") as logs:
            with self.assertRaisesRegex(RuntimeError, "reached-live"):
                main()
            self.assertTrue(start.call_args.kwargs["live_100_brl"])
            self.assertEqual(start.call_args.args[2:4], ("KSL2", False))
        self.assertIn("Krypton iniciando", logs.output[0])
        self.assertTrue(any("Krypton encerrado por erro" in line for line in logs.output))

    def test_heartbeat_reports_completed_cycles_and_recovery(self):
        runner = Mock()
        runner.tick.side_effect = [None, None, TimeoutError("timeout"), None, None, KeyboardInterrupt]
        with patch("krypton.time.sleep"), patch("krypton.time.monotonic", side_effect=[0, 3, 9, 69]), \
             self.assertLogs("Krypton") as logs, self.assertRaises(KeyboardInterrupt):
            run_cycles(runner)
        self.assertEqual([line.split("Krypton:")[1] for line in logs.output], [
            "Krypton rodando. Ciclo concluído.",
            "Ciclo adiado: timeout",
            "Krypton rodando. Ciclo concluído após falha.",
            "Krypton rodando. Ciclo concluído.",
        ])

    @patch("krypton.KrakenClient")
    def test_missing_enable_flag_refuses_before_account_access(self, client):
        with patch("sys.argv", ["krypton.py", "live", "--exchange", "kraken", "--strategy", "KSL2"]):
            with self.assertRaises(SystemExit):
                main()
        client.assert_not_called()
