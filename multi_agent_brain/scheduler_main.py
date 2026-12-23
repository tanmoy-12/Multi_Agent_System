import asyncio
import argparse
import json
import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multi_agent_brain.models.execution_plan import ExecutionPlan
from multi_agent_brain.runtime import build_system


async def main():
    parser = argparse.ArgumentParser(
        description="Execute an execution plan and print the run as it happens.")
    parser.add_argument("plan_file", help="Path to execution_plan.json")
    parser.add_argument("--max-concurrent", type=int, default=5,
                        help="Tasks allowed to run at once (default: 5).")
    args = parser.parse_args()

    with open(args.plan_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    plan = ExecutionPlan.model_validate(data)

    # Agents, tools, executor and scheduler all come from one place, shared with the
    # UI -- see multi_agent_brain/runtime.py for why that matters.
    scheduler, _output_manager = build_system(
        plan, max_concurrent=args.max_concurrent)

    print("\n========================================")
    print("MULTI-AGENT SCHEDULER")
    print("========================================")
    print(f"Plan: {plan.plan_id}")
    print(f"Goal: {plan.user_goal}\n")

    result = await scheduler.run()

    print("\n----------------------------------------")
    print("EXECUTION COMPLETE")
    print("----------------------------------------")
    print(f"Completed: {len(result.completed_tasks)}")
    print(f"Failed: {len(result.failed_tasks)}")
    print(f"Blocked: {len(result.blocked_tasks)}")
    print(f"\nFinal Output:\n{result.final_output}")

    os.makedirs("outputs", exist_ok=True)
    with open(f"outputs/{plan.plan_id}_result.json", "w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, indent=2, default=str)


if __name__ == "__main__":
    asyncio.run(main())
