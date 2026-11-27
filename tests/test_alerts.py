"""Alert formatting, per-service request shapes, and the bar-close wake schedule."""
from __future__ import annotations

import json
import socket
import ssl
import sys
from datetime import datetime, timezone
from pathlib import Path

from stocks.alerts import _request, format_alert, notify, send
from stocks.models import ArmedSignal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from run_alerts import next_wake  # noqa: E402

SIG = ArmedSignal(
    tracking_id=1, ticker="NVDA", signal="STRONG_BUY", entry=180.25, stop=178.0,
    target=183.62, rr_ratio=1.5, total_score=74.0, reason="Strong long setup",
    as_of="2026-09-24T18:35:00+00:00",
)


def test_format_alert_carries_the_trade_levels():
    title, body = format_alert(SIG)
    assert title == "NVDA LONG @ 180.25 (STRONG_BUY)"
    assert "Stop 178.00" in body and "Target 183.62 (1.5R)" in body
    assert "bar 14:35 ET" in body
    assert title.isascii()


def test_ntfy_gets_plain_text_with_headers():
    req = _request("https://ntfy.sh/my-topic", *format_alert(SIG), SIG)
    assert req.get_header("Title") == "NVDA LONG @ 180.25 (STRONG_BUY)"
    assert req.get_header("Priority") == "high"
    assert req.data.decode().startswith("Stop 178.00")


def test_discord_and_slack_get_their_json_shapes():
    d = _request("https://discord.com/api/webhooks/1/x", "T", "B", SIG)
    s = _request("https://hooks.slack.com/services/x", "T", "B", SIG)
    assert json.loads(d.data) == {"content": "**T**\nB"}
    assert json.loads(s.data) == {"text": "*T*\nB"}


def test_generic_url_gets_the_signal_fields():
    req = _request("https://example.com/hook", "T", "B", SIG)
    payload = json.loads(req.data)
    assert payload["signal"]["ticker"] == "NVDA"


def test_notify_is_a_no_op_without_a_url():
    assert notify([SIG], "") == []


def test_unreachable_endpoint_reports_instead_of_raising():
    assert send("http://127.0.0.1:9/nothing-listens-here", "T", "B") is not None


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_send_verifies_tls_against_the_certifi_bundle(monkeypatch):
    """The Windows store rejected ntfy.sh's Let's Encrypt chain as expired."""
    import certifi
    import stocks.alerts as alerts

    seen = {}

    def fake_urlopen(req, timeout, context):
        seen["context"] = context
        return _Resp()

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_urlopen)
    assert send("https://ntfy.sh/topic", "T", "B") is None
    ctx = seen["context"]
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    bundle = ssl.create_default_context(cafile=certifi.where())
    assert len(ctx.get_ca_certs()) == len(bundle.get_ca_certs())


def test_send_retries_a_timeout_once_but_not_other_errors(monkeypatch):
    import stocks.alerts as alerts
    from urllib.error import URLError

    calls = []

    def flaky(req, timeout, context):
        calls.append(1)
        if len(calls) == 1:
            raise URLError(socket.timeout("The handshake operation timed out"))
        return _Resp()

    monkeypatch.setattr(alerts.urllib.request, "urlopen", flaky)
    assert send("https://ntfy.sh/topic", "T", "B") is None
    assert len(calls) == 2

    calls.clear()

    def cert_fail(req, timeout, context):
        calls.append(1)
        raise URLError(ssl.SSLCertVerificationError("certificate has expired"))

    monkeypatch.setattr(alerts.urllib.request, "urlopen", cert_fail)
    assert "expired" in send("https://ntfy.sh/topic", "T", "B")
    assert len(calls) == 1


def test_next_wake_lands_just_after_the_next_bar_close():
    now = datetime(2026, 9, 24, 18, 37, 0, tzinfo=timezone.utc)
    assert next_wake(now, 75) == datetime(2026, 9, 24, 18, 41, 15, tzinfo=timezone.utc)
    # Inside the lag window of the bar that just closed: wake for that bar.
    early = datetime(2026, 9, 24, 18, 35, 30, tzinfo=timezone.utc)
    assert next_wake(early, 75) == datetime(2026, 9, 24, 18, 36, 15, tzinfo=timezone.utc)


def test_deliver_logs_every_alert_with_its_push_outcome(tmp_path):
    from stocks.alerts import deliver
    from stocks.storage import Storage

    storage = Storage(tmp_path / "t.sqlite3")
    short = SIG.model_copy(update={"tracking_id": 2, "ticker": "TSLA", "signal": "SHORT_CANDIDATE"})
    errors = deliver([SIG, short], "http://127.0.0.1:9/ntfy-down", storage, "runner")
    assert len(errors) == 2
    rows = storage.load_alerts()
    assert {r["ticker"] for r in rows} == {"NVDA", "TSLA"}
    assert all(r["delivered"] == 0 and r["delivery_error"] for r in rows)
    assert {r["direction"] for r in rows} == {1, -1}

    # No URL: still logged (the Alerts tab shows it), just not pushed. A repeat of
    # the same tracking_id (dashboard and runner racing) is not logged twice.
    third = SIG.model_copy(update={"tracking_id": 3})
    assert deliver([third, SIG], "", storage, "dashboard") == []
    rows = storage.load_alerts()
    assert len(rows) == 3
    new = next(r for r in rows if r["tracking_id"] == 3)
    assert new["channel"] is None and new["delivered"] == 0 and new["delivery_error"] is None


def test_channel_name_matches_request_routing():
    from stocks.alerts import channel_name
    assert channel_name("https://ntfy.sh/x") == "ntfy"
    assert channel_name("https://discord.com/api/webhooks/1/x") == "discord"
    assert channel_name("https://hooks.slack.com/services/x") == "slack"
    assert channel_name("https://example.com/hook") == "webhook"
    assert channel_name("") is None


def test_deliver_sweeps_up_a_signal_armed_but_never_alerted(tmp_path):
    """A scan cut off between arming and delivery must still alert on the next one."""
    from stocks.alerts import deliver
    from stocks.storage import Storage

    storage = Storage(tmp_path / "t.sqlite3")
    tid = storage.record_tracked_signal(
        ticker="COIN", signal="BUY_CANDIDATE", direction=1, entry=300.0, stop=297.0,
        target=304.5, stop_dollars=3.0, target_dollars=4.5, atr14=2.0,
        entry_ts="2026-09-28T19:15:00+00:00", total_score=49.0,
    )
    # The interrupted scan never called deliver; the next scan armed nothing new.
    assert deliver([], "", storage, "dashboard") == []
    rows = storage.load_alerts()
    assert [r["tracking_id"] for r in rows] == [tid]
    assert rows[0]["ticker"] == "COIN" and rows[0]["rr_ratio"] == 1.5
    assert "late alert" in rows[0]["reason"]

    # Already alerted: neither a sweep nor a racing process pushes it again.
    assert deliver([], "http://127.0.0.1:9/ntfy-down", storage, "runner") == []
    assert len(storage.load_alerts()) == 1


def test_push_failure_streak_clears_once_a_push_succeeds(tmp_path, monkeypatch):
    import stocks.alerts as alerts
    from stocks.alerts import deliver
    from stocks.storage import Storage

    storage = Storage(tmp_path / "t.sqlite3")
    assert storage.push_failure_streak() is None
    deliver([SIG], "http://127.0.0.1:9/ntfy-down", storage, "runner")
    second = SIG.model_copy(update={"tracking_id": 2, "ticker": "TSLA"})
    deliver([second], "http://127.0.0.1:9/ntfy-down", storage, "runner")
    streak = storage.push_failure_streak()
    assert streak["count"] == 2 and streak["error"]

    monkeypatch.setattr(alerts.urllib.request, "urlopen", lambda req, timeout, context: _Resp())
    third = SIG.model_copy(update={"tracking_id": 3, "ticker": "AMD"})
    assert deliver([third], "https://ntfy.sh/topic", storage, "runner") == []
    assert storage.push_failure_streak() is None
