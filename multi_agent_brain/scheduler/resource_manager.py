# multi_agent_brain/scheduler/resource_manager.py
import asyncio

class ResourceManager:
    """How many tasks may run at once, across the whole plan.

    Per-agent limits are not kept here: the agent is only known after routing,
    which happens inside the executor, so each agent's declared
    ``max_concurrency`` is enforced there (``TaskExecutor._slot_for``). This
    class used to carry an unused ``running_agents`` dict that implied otherwise.
    """

    def __init__(self, max_concurrent_tasks: int = 5):
        self.semaphore = asyncio.Semaphore(max_concurrent_tasks)

    async def acquire(self):
        await self.semaphore.acquire()

    def release(self):
        self.semaphore.release()