"""Live dashboard for the multi-agent system: web and terminal renderers.

Both read the same :class:`~multi_agent_brain.ui.bus.RunSession`, which is fed from
the scheduler's event tap. Nothing in here is an agent and nothing changes how a plan
executes; it is a viewer onto a run.
"""
from .bus import RunSession
from .runner import available_plans, run_goal, run_plan_file

__all__ = ["RunSession", "available_plans", "run_goal", "run_plan_file"]
