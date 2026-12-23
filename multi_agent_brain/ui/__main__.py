"""Entry point for both renderers.

    python -m multi_agent_brain.ui                       # web dashboard on :8000
    python -m multi_agent_brain.ui --port 8080
    python -m multi_agent_brain.ui --tui "your goal"      # terminal, free-text goal
    python -m multi_agent_brain.ui --tui --plan test_outputs/analysis_plans/plan_six_agents.json
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m multi_agent_brain.ui",
        description="Live dashboard for the multi-agent system.")
    parser.add_argument("goal", nargs="?", default=None,
                        help="Instruction to run (TUI mode only).")
    parser.add_argument("--tui", action="store_true",
                        help="Render in the terminal instead of serving the web UI.")
    parser.add_argument("--plan", default=None,
                        help="Execute this plan JSON instead of planning a goal.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Web UI bind address (default: 127.0.0.1, local only).")
    parser.add_argument("--port", type=int, default=8000, help="Web UI port.")
    parser.add_argument("--max-concurrent", type=int, default=5,
                        help="Tasks allowed to run at once (default: 5).")
    args = parser.parse_args()

    if args.tui or args.plan or args.goal:
        if not args.plan and not args.goal:
            parser.error("TUI mode needs either a goal or --plan.")
        from .tui import run_tui
        run_tui(goal=args.goal, plan_path=args.plan,
                max_concurrent=args.max_concurrent)
        return 0

    from .server import serve
    print(f"\n  Multi-Agent OS  ->  http://{args.host}:{args.port}\n")
    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
