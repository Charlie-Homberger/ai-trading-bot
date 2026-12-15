"""Minimal Alpaca trading API client (REST). Paper and live use different URLs
AND different API keys, so a paper key can never accidentally trade real money."""
import os

import requests

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"


class Alpaca:
    def __init__(self, live: bool = False):
        self.live = live
        self.base = LIVE_URL if live else PAPER_URL
        pre = "ALPACA_LIVE_" if live else "ALPACA_"
        key, sec = os.getenv(pre + "API_KEY"), os.getenv(pre + "SECRET_KEY")
        if not key or not sec:
            raise RuntimeError(f"Set {pre}API_KEY and {pre}SECRET_KEY in your environment / .env")
        self.h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}

    def _req(self, method, path, **kw):
        r = requests.request(method, self.base + path, headers=self.h, timeout=30, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"Alpaca {method} {path} -> {r.status_code}: {r.text}")
        return r.json() if r.text else {}

    def account(self):
        return self._req("GET", "/v2/account")

    def clock(self):
        return self._req("GET", "/v2/clock")

    def positions(self) -> dict:
        return {p["symbol"]: p for p in self._req("GET", "/v2/positions")}

    def open_orders(self):
        return self._req("GET", "/v2/orders", params={"status": "open"})

    def cancel_all(self):
        return self._req("DELETE", "/v2/orders")

    def market_order(self, symbol: str, notional: float, side: str, client_id: str):
        """Dollar-amount (fractional) market order. Day-only."""
        return self._req("POST", "/v2/orders", json={
            "symbol": symbol, "notional": f"{abs(notional):.2f}", "side": side,
            "type": "market", "time_in_force": "day", "client_order_id": client_id})

    def close_position(self, symbol: str):
        return self._req("DELETE", f"/v2/positions/{symbol}")
