"""Memory service (topic 15): B0 log baseline, B1 plain mem0, B2 mem0 + our state policies."""
import os

# mem0 sends usage telemetry to PostHog unless disabled; it reads the flag at import time.
os.environ.setdefault("MEM0_TELEMETRY", "False")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
