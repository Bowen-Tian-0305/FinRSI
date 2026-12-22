"""Offline contracts for the private CLI tools. No DB, credentials or market data."""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from scripts import private_audit_2026 as audit
from scripts import private_collect_snapshot as live

DAY = date(2026, 3, 5)
FIRST, SECOND = list(live.PILOT)[:2]


def item(code, uid):
    return dict(
        secCode=code, announcementId=uid, announcementTitle="test", announcementTime=1_772_640_000_000
    )


def fake_feed(row):
    frame = MagicMock()
    frame.astype.return_value.where.return_value.to_dict.return_value = [row]
    return lambda: frame


class PrivateTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.private = self.root / "local_private"
        for guard in (
            patch.object(live, "PRIVATE", self.private),
            patch("socket.socket.connect", side_effect=AssertionError("network")),
            patch("subprocess.run", side_effect=AssertionError("process")),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def test_dry_runs_do_nothing(self):
        with (
            patch.object(live, "collect") as collect,
            patch.object(audit, "database") as db,
            patch.object(audit, "active_panel") as panel,
        ):
            self.assertEqual(audit.main(["--dry-run"]), 0)
            self.assertEqual(live.main([]), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(live.main(["--dry-run", "--once", "--limit-symbols", "2"]), 0)
            self.assertEqual(json.loads(out.getvalue())["symbols"], [FIRST, SECOND])
            collect.assert_not_called()
            db.assert_not_called()
            panel.assert_not_called()
            self.assertFalse(self.private.exists())

    def test_psql_read_only_and_no_startup_scripts(self):
        with (
            patch.dict(
                os.environ,
                PGOPTIONS="-c default_transaction_read_only=off",
                PGHOSTADDR="external",
                PGSERVICE="external",
            ),
            patch("subprocess.run") as run,
        ):
            run.return_value.stdout = 'on\n{"n":1}\n'
            self.assertEqual(audit.database(DAY), [{"n": 1}])
            cmd = run.call_args.args[0]
            opts = run.call_args.kwargs
            self.assertTrue({"-X", "-w", "127.0.0.1", "quant_engine", "ON_ERROR_STOP=1"} <= set(cmd))
            self.assertIn("default_transaction_read_only=on", opts["env"]["PGOPTIONS"])
            self.assertNotIn("PGHOSTADDR", opts["env"])
            self.assertNotIn("PGSERVICE", opts["env"])
            self.assertTrue(opts["check"])
            sql = opts["input"].upper().strip()
            self.assertTrue(sql.startswith("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;"))
            self.assertTrue(sql.endswith("ROLLBACK;"))
            self.assertNotRegex(
                sql, r"\b(INSERT|DELETE|UPDATE|CREATE|DROP|ALTER|COPY|TRUNCATE|COMMIT)\b"
            )
            self.assertIn("FROM PUBLIC.RAW_NEWS", sql)
            self.assertIn("FROM PUBLIC.RAW_ANNOUNCEMENTS", sql)
            run.return_value.stdout = "off\n"
            with self.assertRaises(RuntimeError):
                audit.database(DAY)

    def test_active_marker_and_projected_panel(self):
        data = self.root / "data"
        panel = data / "snapshot_test"
        panel.mkdir(parents=True)
        marker = data / "active.txt"
        marker.write_text("snapshot_test")
        self.assertEqual(audit.active_panel(self.root), panel)
        (panel / "A_P.parquet").touch()
        pq = MagicMock()
        table = pq.ParquetFile.return_value
        column = FIRST + ".SH"
        table.schema.names = ["other", column, "trade_date"]
        table.read.return_value.to_pydict.return_value = {
            "trade_date": ["2026-02-27", "2026-03-02", "2026-03-03", "2026-03-04", "2026-03-06"],
            column: [9, 1, None, float("nan"), 9],
        }
        with patch.dict(sys.modules, {"pyarrow": SimpleNamespace(parquet=pq), "pyarrow.parquet": pq}):
            days, fields = audit.panel_days(panel, "P", DAY)
            self.assertEqual(len(days), 3)
            self.assertEqual(fields[FIRST], {"2026-03-02"})
            self.assertIsNone(audit.panel_days(panel, "ROE", DAY))
            table.read.assert_called_once_with(columns=["trade_date", column], use_threads=False)
        marker.write_text("../other")
        with self.assertRaises(ValueError):
            audit.active_panel(self.root)

    def test_matrix_gaps_and_market_thresholds(self):
        rows = [
            dict(kind="news", source="新浪", day=d, n=3, mentions={FIRST: 2})
            for d in ("2026-03-01", "2026-03-04")
        ]
        rows.extend(
            dict(kind="announcement", day=f"2026-03-0{d}", code=code, n=n)
            for d, code, n in [
                (1, "*", 599),
                (2, "*", 600),
                (3, "*", 1199),
                (3, FIRST, 1),
                (4, "*", 1201),
            ]
        )
        days = {"2026-03-02", "2026-03-03"}

        def panel_data(panel, field, through):
            return days, {FIRST: {"2026-03-02"} if field == "ROE" else days}

        with patch.object(audit, "panel_days", panel_data):
            report = audit.summarize(rows, self.root, DAY)
        self.assertEqual(len(report["matrix"]), 20)
        for months in report["matrix"].values():
            self.assertEqual(len(months), 10)
            self.assertEqual(months["2026-12"]["announcements"], 0)
        march = report["matrix"][FIRST]["2026-03"]
        self.assertEqual(march["factorlab"]["price_complete_days"], 2)
        self.assertEqual(march["factorlab"]["financial_complete_days"], 1)
        self.assertEqual(march["announcements"], 1)
        self.assertEqual(march["news_mentions"]["新浪"], 4)
        sources = report["news"]["sources"]
        self.assertEqual(sources["新浪"]["monthly"]["2026-03"], 6)
        self.assertEqual(
            sources["新浪"]["zero_observation_intervals"],
            [
                dict(start="2026-03-02", end="2026-03-03", days=2),
                dict(start="2026-03-05", end="2026-03-05", days=1),
            ],
        )
        self.assertEqual(sources["富途"]["zero_observation_intervals"][0]["days"], 5)
        limits = report["cninfo"]["thresholds"]
        self.assertEqual(limits["600"]["days_at_or_above"], 3)
        self.assertEqual(limits["1200"]["days_at_limit"], 1)
        self.assertEqual(limits["1200"]["days_at_or_above"], 2)
        self.assertEqual(limits["1200"]["absent_on_flagged_days"][FIRST], ["2026-03-04"])
        self.assertIsNone(report["cninfo"]["missed_fraction"])

    def test_audit_output_and_failure_preserves_previous(self):
        with (
            patch.object(audit, "database", return_value=[]) as db,
            patch.object(audit, "active_panel", return_value=self.root),
            patch.object(audit, "panel_days", return_value=({"2026-03-02"}, {})),
        ):
            self.assertEqual(audit.main([]), 0)
            path = self.private / "audit_2026_report.json"
            before = path.read_bytes()
            self.assertEqual(len(json.loads(before)["matrix"]), 20)
            db.side_effect = ConnectionError
            self.assertEqual(audit.main([]), 1)
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(list(self.private.iterdir()), [path])

    def test_individual_query_over_1200(self):
        def page(endpoint, params):
            self.assertEqual(endpoint, "hisAnnouncement/query")
            self.assertEqual(params["stock"], f"{FIRST},org")
            self.assertEqual(params["seDate"], "2026-03-05~2026-03-05")
            start = (params["pageNum"] - 1) * 30
            return dict(
                totalAnnouncement=1201,
                announcements=[item(FIRST, str(i)) for i in range(start, min(start + 30, 1201))],
            )

        with patch.object(live, "get_json", side_effect=page) as fetch:
            batches = list(live.announcements(FIRST, "org", DAY.isoformat()))
            self.assertEqual(sum(len(rows) for _, rows in batches), 1201)
            self.assertEqual(fetch.call_count, 41)

    def test_no_market_fallback_or_mixed_pages(self):
        with patch.object(live, "get_json") as fetch:
            with self.assertRaises(ValueError):
                list(live.announcements(FIRST, "", "day"))
            fetch.assert_not_called()
            for rows in ([item(SECOND, "1")], [item(FIRST, "1")], []):
                fetch.return_value = dict(totalAnnouncement=2, announcements=rows)
                with self.assertRaises(ValueError):
                    list(live.announcements(FIRST, "org", "day"))

    def test_two_symbols_five_feeds_and_immutable_shards(self):
        def query(endpoint, params=None):
            if endpoint == "data/szse_stock.json":
                return dict(stockList=[dict(code=c, orgId="org") for c in [FIRST, SECOND]])
            code = params["stock"].split(",")[0]
            return dict(totalAnnouncement=1, announcements=[item(code, "id" + code)])

        ak = SimpleNamespace(
            stock_info_global_cls=fake_feed({"发布日期": DAY, "发布时间": time(9), "内容": "甲"}),
            stock_info_global_em=fake_feed({"发布时间": "t1", "摘要": "乙", "链接": "link"}),
            stock_info_global_sina=fake_feed({"时间": "t2", "内容": "丙"}),
            stock_info_global_futu=fake_feed({"发布时间": "t3", "内容": "丁"}),
            stock_info_global_ths=fake_feed({"发布时间": "t4", "内容": "戊"}),
        )
        with patch.dict(sys.modules, {"akshare": ak}), patch.object(live, "get_json", query):
            for _ in range(2):
                self.assertEqual(live.main(["--once", "--limit-symbols", "2"]), 0)
                if _ == 0:
                    original = {p: p.read_bytes() for p in self.private.rglob("*") if p.is_file()}
        self.assertEqual(len(original), 2)
        self.assertTrue(all(p.read_bytes() == data for p, data in original.items()))
        manifests = list(self.private.glob("live_snapshots/*/*.manifest.json"))
        self.assertEqual(len(manifests), 2)
        for path in manifests:
            manifest = json.loads(path.read_bytes())
            self.assertEqual(path.parent.name, manifest["started_at_utc8"][:10])
            raw = (path.parent / manifest["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["sha256"])
            records = [json.loads(line) for line in raw.splitlines()]
            self.assertEqual(len(records), 7)
            self.assertEqual(manifest["records"], 7)
            self.assertEqual({r["source"] for r in records}, set(live.FEEDS) | {"cninfo"})
            self.assertEqual(records[2]["published_at_raw"], "2026-03-05 09:00:00")
            for row in records:
                self.assertTrue(row["raw_id"] and row["published_at_raw"] and row["schema_version"])
                self.assertEqual(row["fetch_status"], "ok")
                received = datetime.fromisoformat(row["received_at_utc8"])
                persisted = datetime.fromisoformat(row["persisted_at_utc8"])
                self.assertEqual(received.tzinfo, live.UTC8)
                self.assertEqual(persisted.tzinfo, live.UTC8)
                self.assertLessEqual(received, persisted)
                payload = json.dumps(
                    row["payload"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode()
                self.assertEqual(hashlib.sha256(payload).hexdigest(), row["full_content_sha256"])

    def test_full_hash_not_prefix(self):
        records = [live.record("新浪", {"内容": "x" * 25 + ch, "时间": "t"}, "t") for ch in "ab"]
        self.assertNotEqual(records[0]["raw_id"], records[1]["raw_id"])
        self.assertNotEqual(records[0]["full_content_sha256"], records[1]["full_content_sha256"])

    def test_rate_limit_empty_invalid_and_timeout(self):
        def feed(suffix):
            if suffix == "cls":
                raise TimeoutError
            if suffix == "em":
                yield "t", [{"摘要": "missing time"}]
            yield "t", []

        error = HTTPError("mock", 429, "limited", {}, None)
        with patch.object(live, "get_json", side_effect=error), patch.object(live, "news", feed):
            result = live.collect([FIRST])
        self.assertEqual(result["records"], 0)
        self.assertEqual(
            [r["fetch_status"] for r in result["fetches"]],
            ["rate_limited", "timeout", "invalid_response", "empty", "empty", "empty"],
        )
        self.assertEqual(result["sha256"], hashlib.sha256(b"").hexdigest())

    def test_symlink_refused(self):
        self.private.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            live.collect([FIRST])
        self.assertFalse((self.root / "live_snapshots").exists())

    def test_transport_and_partial_page_failure(self):
        response = io.BytesIO(b'{"stockList":[]}')
        with patch.object(live, "build_opener") as build:
            request = build.return_value.open
            request.return_value = response
            self.assertEqual(live.get_json("data/szse_stock.json"), {"stockList": []})
            self.assertEqual(
                request.call_args.args[0].full_url, "https://www.cninfo.com.cn/new/data/szse_stock.json"
            )
            self.assertEqual(request.call_args.kwargs["timeout"], 30)
            handler, = build.call_args.args
            self.assertIsInstance(handler, live.ProxyHandler)
            self.assertEqual(handler.proxies, {})
        page = dict(totalAnnouncement=2, announcements=[item(FIRST, "1")])
        with patch.object(live, "get_json", side_effect=[page, {"code": 429}]):
            stream = io.BytesIO()
            result = live.capture(
                stream, hashlib.sha256(), "cninfo", FIRST, live.announcements(FIRST, "org", "day")
            )
            self.assertEqual(result["fetch_status"], "rate_limited")
            self.assertEqual(result["records"], 1)
            self.assertEqual(json.loads(stream.getvalue())["raw_id"], "1")

    def test_news_direct_scope_and_timeout_restoration(self):
        proxies = dict(HTTPS_PROXY="invalid", http_proxy="invalid", ALL_PROXY="invalid",
                       no_proxy="example.org", NO_PROXY="example.net", Http_Proxy="invalid")

        def fail():
            self.assertEqual(os.environ["no_proxy"], "*")
            self.assertEqual(os.environ["NO_PROXY"], "*")
            for key in proxies:
                if key.lower() != "no_proxy":
                    self.assertNotIn(key, os.environ)
            raise TimeoutError

        ak = SimpleNamespace(stock_info_global_cls=fail)
        with (patch.dict(os.environ, proxies), patch.dict(sys.modules, {"akshare": ak}),
              patch.object(live.signal, "alarm") as alarm):
            before = dict(os.environ)
            result = live.capture(io.BytesIO(), hashlib.sha256(), "财联社", None, live.news("cls"))
            self.assertEqual(result["fetch_status"], "timeout")
            self.assertEqual(result["records"], 0)
            self.assertEqual(result["error_type"], "TimeoutError")
            self.assertEqual([c.args for c in alarm.call_args_list], [(30,), (0,)])
            self.assertEqual(dict(os.environ), before)
            ak.stock_info_global_cls = fake_feed({"内容": "ok"})
            self.assertEqual(next(live.news("cls"))[1], [{"内容": "ok"}])
            self.assertEqual(dict(os.environ), before)

    def test_empty_and_malformed_responses(self):
        with patch.object(
            live, "get_json", return_value={"totalAnnouncement": 0, "announcements": None}
        ):
            self.assertEqual(list(live.announcements(FIRST, "org", "day")), [])
        for row in ({"内容": "body"}, {"内容": "body", "发布时间": "09:00:00"}):
            with self.assertRaises(ValueError):
                live.record("财联社", row, "t")
        with self.assertRaises(ValueError):
            live.record("新浪", {"内容": "", "时间": "t"}, "t")
