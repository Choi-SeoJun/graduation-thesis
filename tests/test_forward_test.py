import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import forward_test
from src.execution import Session, kospi_sell_tax, run_account
from src.fetch_market import write_csv
from src.server_setup import digest


class ForwardTest(TestCase):
    def test_quarter_boundaries_without_liquidation(self):
        days = [date(2025,12,30), date(2026,1,2), date(2026,3,31),
                date(2026,4,1), date(2026,6,30), date(2026,7,1), date(2026,9,30)]
        prices = (100,110,125,115,130,150)
        sessions = [Session(day, prev, Decimal(px), Decimal(px), "open", True)
                    for day, prev, px in zip(days[1:], days[:-1], prices, strict=True)]
        ledger = run_account(sessions, {days[0]:True})
        whole, q1, q2, q3 = forward_test.period_rows("X","baseline","buy_hold",ledger,[])
        self.assertEqual((q1["end_booked_krw"],q2["end_booked_krw"]),
                         (q2["start_booked_krw"],q3["start_booked_krw"]))
        self.assertEqual((q1["trades"],q2["trades"],q3["trades"],whole["trades"]), (1,0,1,2))
        self.assertEqual(q2["booked_max_drawdown_pct"], Decimal(100)*(1-ledger[3].booked_equity/ledger[2].booked_equity))
        self.assertEqual(kospi_sell_tax(days[-1]), Decimal(".002"))
        with self.assertRaises(ValueError):
            kospi_sell_tax(date(2026,10,1))

    def test_et_only_conditions_leave_unaudited_union_missing(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            daily, coverage = path/"daily.csv", path/"coverage.json"
            sessions = [Session(date(2026,1,2), date(2025,12,30), Decimal(100), Decimal(100), "open", True),
                        Session(date(2026,1,5), date(2026,1,2), Decimal(100), Decimal(100), "open", True)]
            rows = [dict(symbol="X",date=str(s.day),contract_signed=1,contract_terminated=0,
                         contract_reports=1,union_contract_signed="") for s in sessions]
            write_csv(daily, list(rows[0]), rows)
            info = dict(ready_conditions={"X":["contracts"]},daily_sha256=digest(daily))
            coverage.write_text(json.dumps(info))
            decisions = [{"date":"2025-12-30","contract_signed":7},{"date":"2026-01-02"}]
            with patch.object(forward_test, "DAILY", daily), patch.object(forward_test, "COVERAGE", coverage):
                self.assertEqual(forward_test.attach_news("X", sessions, decisions), ["contracts"])
                self.assertEqual([int(r["contract_signed"]) for r in decisions], [7,1])
                self.assertNotIn("union_contract_signed", decisions[1])
                rows[0]["contract_signed"] = ""
                write_csv(daily, list(rows[0]), rows)
                with self.assertRaisesRegex(ValueError, "hash"):
                    forward_test.attach_news("X", sessions, decisions)
                info["daily_sha256"] = digest(daily)
                coverage.write_text(json.dumps(info))
                with self.assertRaises(ValueError):
                    forward_test.attach_news("X", sessions, decisions)
