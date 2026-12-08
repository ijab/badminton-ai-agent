"""In-memory rate limits and a daily cost cap for the public demo.

The demo has no sign-in, so anyone with the link can spend money on model
calls. Three limits bound that:

    burst    how many messages one session may send per minute
    session  how many one session may send per day
    global   how many the whole service may serve per day

The global limit is the cost cap. Once it is reached the service answers
with a short notice instead of calling the model, so the bill stops.

A rejected request never reaches the agent, so it costs nothing.

All counters live in memory, which means one container holds one budget.
If the service ever runs more than one task, each task gets its own
counters and the real global limit is the configured one times the task
count. Keep the demo at a single task, or move these counters into a
shared store such as Redis.

Tune without rebuilding the image, through environment variables:

    LIMIT_BURST_PER_MINUTE   default 6
    LIMIT_SESSION_PER_DAY    default 40
    LIMIT_GLOBAL_PER_DAY     default 400
    LIMIT_TIMEZONE           default America/New_York; decides when the day rolls

Setting any limit to 0 turns that one off. The notices shown to visitors
follow UI_LANG, the same variable web_ui.py uses.
"""
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _int_env(name: str, default: int) -> int:
    """Read a whole number from the environment. A bad value falls back to the default."""
    try:
        return max(0, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


BURST_PER_MINUTE = _int_env("LIMIT_BURST_PER_MINUTE", 6)
SESSION_PER_DAY = _int_env("LIMIT_SESSION_PER_DAY", 40)
GLOBAL_PER_DAY = _int_env("LIMIT_GLOBAL_PER_DAY", 400)
BURST_WINDOW_SECONDS = 60

_WANTED_TZ = os.getenv("LIMIT_TIMEZONE", "America/New_York")
try:
    # Debian slim images ship no zone database. requirements.txt installs the
    # tzdata package so this works; if it is ever missing, fall back to UTC
    # rather than taking the service down over a time zone.
    TZ = ZoneInfo(_WANTED_TZ)
    TZ_NAME = _WANTED_TZ
except (ZoneInfoNotFoundError, ValueError):
    print(f"zone {_WANTED_TZ!r} not available, counting days in UTC instead")
    TZ = timezone.utc
    TZ_NAME = "UTC"

# These sentences are shown to the visitor, so they follow the same UI_LANG
# that web_ui.py reads.
UI_LANG = "en" if os.getenv("UI_LANG", "zh").strip().lower().startswith("en") else "zh"

NOTICES = {
    "zh": {
        "too_fast": "你问得有点快，歇一分钟再来吧。",
        "session_done": "你今天在这个演示里的提问次数用完了，明天再来。",
        "global_done": "今天这个演示的额度用完了，明天再来。这是一个个人项目，每天的模型调用有上限。",
    },
    "en": {
        "too_fast": "That was quick. Give it a minute before asking again.",
        "session_done": "You have used up your questions on this demo for today. Come back tomorrow.",
        "global_done": ("The demo has used up today's allowance. Come back tomorrow. "
                        "This is a personal project, so model calls are capped each day."),
    },
}

TOO_FAST = NOTICES[UI_LANG]["too_fast"]
SESSION_DONE = NOTICES[UI_LANG]["session_done"]
GLOBAL_DONE = NOTICES[UI_LANG]["global_done"]


class _Limiter:
    """Counts requests per session and in total, and clears the counts each day."""

    def __init__(self):
        self._lock = threading.Lock()
        self._day = None
        self._global_today = 0
        self._session_today = defaultdict(int)
        self._recent = defaultdict(deque)   # session -> request times inside the burst window

    def _roll_day_if_needed(self):
        """Clear the daily counts when the date has changed. Call with the lock held."""
        today = datetime.now(TZ).date().isoformat()
        if today != self._day:
            self._day = today
            self._global_today = 0
            self._session_today.clear()
            self._recent.clear()

    def check(self, session: str):
        """Count one request from this session.

        Returns (True, "") to let it through, or (False, notice) to turn it
        away, where notice is the sentence to show the visitor.
        """
        now = time.monotonic()
        with self._lock:
            self._roll_day_if_needed()

            if GLOBAL_PER_DAY and self._global_today >= GLOBAL_PER_DAY:
                return False, GLOBAL_DONE

            if SESSION_PER_DAY and self._session_today[session] >= SESSION_PER_DAY:
                return False, SESSION_DONE

            times = self._recent[session]
            while times and now - times[0] > BURST_WINDOW_SECONDS:
                times.popleft()
            if BURST_PER_MINUTE and len(times) >= BURST_PER_MINUTE:
                return False, TOO_FAST

            times.append(now)
            self._session_today[session] += 1
            self._global_today += 1
            return True, ""

    def snapshot(self) -> dict:
        """What the counters hold right now. Served by the /usage endpoint."""
        with self._lock:
            self._roll_day_if_needed()
            return {
                "day": self._day,
                "timezone": TZ_NAME,
                "used_today": self._global_today,
                "remaining_today": (max(0, GLOBAL_PER_DAY - self._global_today)
                                    if GLOBAL_PER_DAY else None),
                "sessions_today": len(self._session_today),
                "limits": {
                    "burst_per_minute": BURST_PER_MINUTE or None,
                    "session_per_day": SESSION_PER_DAY or None,
                    "global_per_day": GLOBAL_PER_DAY or None,
                },
            }


limiter = _Limiter()
