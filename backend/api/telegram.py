from __future__ import annotations

import asyncio

import httpx

from backend.core.logger import get_logger

logger = get_logger(__name__)


class TelegramNotifier:
    """Non-blocking async Telegram bot alert & EOD summary dispatcher."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        enabled: bool = False,
    ) -> None:
        self._bot_token = bot_token
        self._chat_id = chat_id
        self._enabled = enabled and bool(bot_token) and bool(chat_id)
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=200)
        self._task: asyncio.Task[None] | None = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._worker(), name="telegram-dispatcher")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def send(self, message: str) -> None:
        if not self._enabled:
            logger.debug("telegram_disabled_skip", preview=message[:80])
            return
        try:
            self._queue.put_nowait(message)
        except asyncio.QueueFull:
            logger.warning("telegram_queue_full_dropping_alert")

    async def send_eod_report(
        self,
        date_str: str,
        gross_pnl: float,
        charges: float,
        net_pnl: float,
        total_trades: int,
        win_rate: float,
    ) -> None:
        msg = (
            f"📊 *KOTAK ALGO EOD REPORT ({date_str})*\n"
            f"• Trades: `{total_trades}` | Win Rate: `{win_rate:.1f}%`\n"
            f"• Gross P&L: `₹{gross_pnl:,.2f}`\n"
            f"• Indian Charges: `₹{charges:,.2f}`\n"
            f"• *Net P&L:* `₹{net_pnl:,.2f}`"
        )
        await self.send(msg)

    async def _worker(self) -> None:
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        async with httpx.AsyncClient(http2=True, timeout=5.0) as client:
            while self._running:
                try:
                    msg = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                try:
                    resp = await client.post(
                        url,
                        json={
                            "chat_id": self._chat_id,
                            "text": msg,
                            "parse_mode": "Markdown",
                            "disable_web_page_preview": True,
                        },
                    )
                    if resp.status_code != 200:
                        logger.warning("telegram_send_failed", status=resp.status_code)
                except Exception as exc:
                    logger.warning("telegram_http_error", error=str(exc))
                await asyncio.sleep(0.1)
