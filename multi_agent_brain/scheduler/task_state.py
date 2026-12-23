# multi_agent_brain/scheduler/task_state.py
from enum import Enum

class TaskState(str, Enum):
    PENDING = "PENDING"
    WAITING_FOR_DEPENDENCIES = "WAITING_FOR_DEPENDENCIES"
    READY = "READY"
    ASSIGNED = "ASSIGNED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    RETRYING = "RETRYING"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"
    #: No agent here can do this work. Distinct from FAILED, which means it broke
    #: and a retry might help, and from BLOCKED, which means something upstream
    #: went wrong. UNSUPPORTED means it was never possible, so the system says so
    #: instead of spending three attempts and a timeout discovering it again.
    UNSUPPORTED = "UNSUPPORTED"