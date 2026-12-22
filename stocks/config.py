from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel
import os


class AppSettings(BaseModel):
    db_path: Path = Path("data/stocks_screening.sqlite3")
    request_timeout_seconds: float = 20.0
    # Push endpoint for new-signal alerts (ntfy topic URL, Discord/Slack webhook, or
    # any URL accepting a POST). Empty = in-dashboard toasts only.
    alert_webhook_url: str = ""
    # Polygon.io / Massive key for backtest history (research only; live scans stay
    # on yfinance). Free Basic plan = 5 calls/minute; set 0 for unlimited plans.
    polygon_api_key: str = ""
    polygon_calls_per_minute: float = 5.0
    # Opt-in: no new trades/alerts while SPY is below its 50-day average.
    market_regime_gate: bool = False
    # Read-only SQL Server source for the "Today Picks" tab: the daily NASDAQ ML
    # classifier (ml_trading_predictions) + AI 7-day Ensemble (ai_prediction_history)
    # in stockdata_db. Empty server = tab shows setup instructions instead.
    sql_server: str = ""
    sql_database: str = "stockdata_db"
    sql_username: str = ""
    sql_password: str = ""
    sql_driver: str = "ODBC Driver 17 for SQL Server"
    sql_trusted_connection: bool = False
    sql_login_timeout_seconds: int = 10

    @property
    def picks_source_configured(self) -> bool:
        if not (self.sql_server and self.sql_database):
            return False
        return self.sql_trusted_connection or bool(self.sql_username and self.sql_password)


def _default_db_path() -> Path:
    # SQLite WAL files inside a OneDrive-synced folder cause lock/sync conflicts,
    # so the database defaults to LOCALAPPDATA instead of the project directory.
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "StocksRealtimeScreening" / "stocks_screening.sqlite3"
    return Path("data/stocks_screening.sqlite3")


def _resolve_db_path(value: Optional[str] = None) -> Path:
    raw_path = value or str(_default_db_path())
    return Path(os.path.expanduser(os.path.expandvars(raw_path)))


def _truthy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def get_settings() -> AppSettings:
    load_dotenv()
    return AppSettings(
        db_path=_resolve_db_path(os.getenv("STOCKS_DB_PATH")),
        alert_webhook_url=(os.getenv("STOCKS_ALERT_WEBHOOK_URL") or "").strip(),
        polygon_api_key=(os.getenv("POLYGON_API_KEY") or "").strip(),
        polygon_calls_per_minute=float(os.getenv("POLYGON_CALLS_PER_MINUTE") or 5.0),
        market_regime_gate=_truthy(os.getenv("STOCKS_MARKET_REGIME_GATE")),
        sql_server=(os.getenv("SQL_SERVER") or "").strip(),
        sql_database=(os.getenv("SQL_DATABASE") or "stockdata_db").strip(),
        sql_username=(os.getenv("SQL_USERNAME") or "").strip(),
        sql_password=os.getenv("SQL_PASSWORD") or "",
        sql_driver=(os.getenv("SQL_DRIVER") or "ODBC Driver 17 for SQL Server").strip(),
        sql_trusted_connection=_truthy(os.getenv("SQL_TRUSTED_CONNECTION")),
        sql_login_timeout_seconds=int(os.getenv("SQL_LOGIN_TIMEOUT_SECONDS") or 10),
    )
