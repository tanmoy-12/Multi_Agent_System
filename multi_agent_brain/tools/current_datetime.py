# multi_agent_brain/tools/current_datetime.py
"""What the time is.

A language model has no clock. Asked "tell me about today's top 10 news", the
research agent searched, read pages, and then reported that it could not tell which
of them were current -- because nothing in the system knew what "today" meant. Every
agent that reasons about recency, deadlines, ages or "latest" needs this, and it is
the cheapest tool here: no network, no model, no dependency.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from .base import BaseTool, tool_error

try:  # Python 3.9+; present on this project's 3.12, but not worth crashing over.
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None
    ZoneInfoNotFoundError = Exception


class CurrentDateTimeTool(BaseTool):
    tool_id = "current_datetime"
    name = "Current Date and Time"
    description = (
        "Returns the current date and time, in UTC and locally, with the weekday "
        "and ISO week. Can shift by a number of days/hours to answer questions "
        "about a date in the past or future. Use before judging whether something "
        "is recent or overdue."
    )

    parameters = {
        "type": "object",
        "properties": {
            "timezone": {"type": "string",
                         "description": "IANA name such as Asia/Kolkata or UTC. "
                                        "Defaults to the machine's local zone."},
            "offset_days": {"type": "number",
                            "description": "Shift the answer by this many days."},
            "offset_hours": {"type": "number",
                             "description": "Shift the answer by this many hours."},
            "format": {"type": "string",
                       "description": "Optional strftime pattern for 'formatted'."},
        },
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        tz_name = (arguments.get("timezone") or "").strip()
        if tz_name:
            if tz_name.upper() == "UTC":
                tz = timezone.utc
            elif ZoneInfo is None:
                return tool_error("named time zones are unavailable on this build; "
                                  "use UTC", "NOT_CONFIGURED")
            else:
                try:
                    tz = ZoneInfo(tz_name)
                except (ZoneInfoNotFoundError, ValueError, KeyError):
                    return tool_error(f"unknown time zone {tz_name!r}; use an IANA "
                                      f"name such as Asia/Kolkata or UTC")
        else:
            tz = datetime.now().astimezone().tzinfo

        try:
            shift = timedelta(days=float(arguments.get("offset_days") or 0),
                              hours=float(arguments.get("offset_hours") or 0))
        except (TypeError, ValueError):
            return tool_error("'offset_days' and 'offset_hours' must be numbers")

        now_utc = datetime.now(timezone.utc) + shift
        local = now_utc.astimezone(tz)

        payload: Dict[str, Any] = {
            "iso": local.isoformat(),
            "utc_iso": now_utc.isoformat(),
            "date": local.date().isoformat(),
            "time": local.strftime("%H:%M:%S"),
            "weekday": local.strftime("%A"),
            "day": local.day,
            "month": local.month,
            "month_name": local.strftime("%B"),
            "year": local.year,
            "iso_week": local.isocalendar().week,
            "timezone": str(tz),
            "utc_offset": local.strftime("%z") or "+0000",
            "unix": int(now_utc.timestamp()),
            "human": local.strftime("%A, %d %B %Y at %H:%M"),
        }

        pattern = arguments.get("format")
        if pattern:
            try:
                payload["formatted"] = local.strftime(str(pattern))
            except (ValueError, TypeError) as exc:
                return tool_error(f"bad strftime pattern: {exc}")

        return payload
