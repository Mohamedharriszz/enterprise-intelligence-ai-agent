import json
import time
from pathlib import Path
from datetime import datetime
from functools import wraps

# Store logs relative to the project directory
PROJECT = Path(__file__).resolve().parents[1]
LOG_FILE = PROJECT / "logs" / "agent_events.jsonl"

def log_event(event_type, details=None, duration_ms=None):
    """Save a structured monitoring event."""
    event = {
        "timestamp": datetime.now().isoformat(),
        "event_type": event_type,
        "details": details or {},
        "duration_ms": duration_ms
    }

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\\n")

    return event

def monitor_function(function):
    """Measure function duration and record errors."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()

        try:
            result = function(*args, **kwargs)
            duration = (time.perf_counter() - start) * 1000

            log_event(
                "function_success",
                {"function": function.__name__},
                round(duration, 2)
            )
            return result

        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000

            log_event(
                "function_error",
                {
                    "function": function.__name__,
                    "error": str(exc)
                },
                round(duration, 2)
            )
            raise

    return wrapper
