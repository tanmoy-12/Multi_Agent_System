# multi_agent_brain/scheduler/agent_selector.py
import logging
from typing import Optional

from ..agents.registry import AgentRegistry
from ..agents.base import BaseAgent
from ..agents.capabilities import (AGENT_IDS, agents_that_write_documents,
                                   named_agents, resolve)
from ..agents.deliverables import formats_wanted
from ..models.execution_plan import TaskExecutionDetail


logger = logging.getLogger(__name__)

# What `agent_type` holds when a plan never chose an agent, read from the model so the
# two cannot drift apart.
DEFAULT_AGENT_TYPE = TaskExecutionDetail.model_fields["agent_type"].default


class AgentSelector:
    """Routes a task to an agent.

    Routing is deliberately conservative: returning no agent (so the task fails loudly)
    is better than handing work to an agent that cannot do it. Previously any agent that
    merely supported the required *tools* was eligible even with zero capability overlap,
    so a task needing capabilities nobody had was still assigned -- picked by tiebreak
    order rather than fitness. That misroutes silently, and gets worse with every agent
    added to the registry.
    """

    def __init__(self, agent_registry: AgentRegistry, tool_registry=None):
        """``tool_registry``, when given, is used to ignore tools that do not exist.

        Required tools are a hard gate, which is right for a tool that exists: an
        agent that cannot drive it should not get the work. It is wrong for a name
        nothing provides. A plan once asked for ``webpage_reader``, which was in the
        planner's vocabulary but was never built; no agent declared it, so the gate
        rejected all six and the task failed with "No capable agent found" -- for
        work the research agent does routinely. The executor never passes such a
        tool anyway, because it resolves tools through the same registry and drops
        what it does not have, so gating on one withholds work for a capability
        nobody was ever going to receive.
        """
        self.registry = agent_registry
        self.tool_registry = tool_registry

    def _known_tools(self, required_tools: set) -> set:
        """Required tools that actually exist; unknown names are dropped."""
        if self.tool_registry is None:
            return required_tools
        known = {t for t in required_tools if self.tool_registry.get(t) is not None}
        missing = required_tools - known
        if missing:
            logger.warning(
                "Ignoring required tool(s) %s: no such tool is registered. Routing "
                "on the remaining %s.", sorted(missing), sorted(known) or "none")
        return known

    @staticmethod
    def _tools_of(agent: BaseAgent) -> set:
        """Every tool the agent can drive, required and optional alike."""
        usable = getattr(agent, "usable_tools", None)
        if usable is None:
            usable = list(getattr(agent, "supported_tools", []) or [])
        return set(usable)

    def _supports_tools(self, agent: BaseAgent, required_tools: set) -> bool:
        return required_tools.issubset(self._tools_of(agent))

    def _deliverable_override(self, task: TaskExecutionDetail,
                              chosen: Optional[BaseAgent]) -> Optional[BaseAgent]:
        """Redirect a task whose output is a file to an agent that can write one.

        The planner applies the same rule, so this is the second line rather
        than the first: it catches a saved plan, a hand-written one, or a plan
        whose ``agent_type`` was decided before this rule existed. A task that
        says "Generate a professionally formatted PDF report" and lands on an
        agent with no way to write a file does not fail -- it quietly answers
        the instruction as if it were a question, which is how a run once
        finished "done" with no document anywhere.
        """
        able = agents_that_write_documents()
        if not able:
            return chosen
        if chosen is not None and chosen.agent_id in able:
            return chosen
        description = getattr(task, "description", "") or ""
        # "Write a Python script that generates a PDF invoice" names a format,
        # but what the task delivers is the *script*. Sending it to the writer
        # would hand over a document about invoices instead of the program
        # that makes them.
        from ..planning.deliverable import CODE, classify
        if classify(description) == CODE:
            return chosen
        wanted = formats_wanted(description)
        if not wanted:
            return chosen
        writer = next((self.registry.get_by_id(a) for a in able
                       if self.registry.get_by_id(a) is not None), None)
        if writer is None:
            return chosen
        logger.info(
            "Task %s asks for %s. %s cannot write a file, so it goes to %s.",
            getattr(task, "task_id", "?"), "/".join(wanted),
            chosen.agent_id if chosen else "the scored winner", writer.agent_id)
        return writer

    def select_agent(self, task: TaskExecutionDetail) -> Optional[BaseAgent]:
        return self._deliverable_override(task, self._select(task))

    def _select(self, task: TaskExecutionDetail) -> Optional[BaseAgent]:
        # Resolved through the alias table, so a plan written in the looser
        # vocabulary a model reaches for ("pandas", "image_analysis") is matched
        # against what agents really publish instead of matching nothing.
        declared_caps = list(getattr(task, 'required_capabilities', []) or [])
        required_caps = resolve(declared_caps)
        # The decomposer sometimes writes an agent's name where a capability
        # belongs. Read as a capability it matches nothing; read as what it plainly
        # says, it is a routing instruction, so it is taken as one.
        requested_agents = named_agents(declared_caps)
        required_caps -= AGENT_IDS
        required_tools = self._known_tools(
            set(getattr(task, 'required_tools', []) or []))
        agent_type = getattr(task, 'agent_type', None)
        if (agent_type in (None, "", DEFAULT_AGENT_TYPE)) and requested_agents:
            # No agent chosen by the plan, but one named among the capabilities.
            for candidate in sorted(requested_agents):
                if self.registry.get_by_id(candidate) is not None:
                    logger.info(
                        "Task %s names '%s' in required_capabilities rather than "
                        "agent_type. Routing it there.",
                        getattr(task, "task_id", "?"), candidate)
                    agent_type = candidate
                    break

        # 1. A named agent is honoured when it can run the required tools, and either
        #    the plan named it deliberately or it shares a declared capability.
        #
        #    `agent_type` carries a default ("reasoning_agent"), so a task that never
        #    chose an agent still arrives with one named. Honouring that unconditionally
        #    routes every capability-only task to the default agent and makes the
        #    scoring below dead code -- which is how a document_understanding task once
        #    reached reasoning_agent. So a value still at the default must earn the
        #    route through capabilities, while a value the plan actually set is trusted:
        #    naming an agent is a routing instruction, and capability vocabularies drift
        #    (this repo's planner asks for "algorithm_implementation", which no agent
        #    publishes, while correctly naming coding_agent).
        if agent_type:
            named = self.registry.get_by_id(agent_type)
            if named is not None:
                chosen_deliberately = agent_type != DEFAULT_AGENT_TYPE
                overlaps = bool(required_caps & resolve(named.capabilities))
                tools_ok = self._supports_tools(named, required_tools)

                # A deliberately named agent is not vetoed by its tool list.
                #
                # required_tools is advice a language model wrote beside the task; the
                # executor does not enforce it either, since it resolves tools from
                # the registry and hands over whatever exists. Letting that advice
                # overrule an explicit routing instruction killed a real run: a
                # "write documentation for the LRU cache" task named coding_agent and
                # asked for web_search, coding_agent does not declare web_search, no
                # other agent matched its capabilities, and the task died with "No
                # capable agent found" -- taking the task that depended on it with it.
                # The mismatch is worth knowing about, so it is logged, not hidden.
                if chosen_deliberately and not tools_ok:
                    logger.warning(
                        "Task %s names '%s' but requires tool(s) %s, which that agent "
                        "does not declare (%s). Honouring the named agent; the tools "
                        "it does not support simply go unused.",
                        getattr(task, "task_id", "?"), agent_type,
                        sorted(required_tools - self._tools_of(named)),
                        sorted(self._tools_of(named)) or "none")
                    tools_ok = True

                # A value still at the default is not a routing instruction, so a
                # single shared capability is not enough to claim the task. "Work
                # out the average order value" declares tabular_analysis,
                # descriptive_statistics and mathematical_reasoning; the reasoning
                # agent publishes the last of the three and used to win here on
                # that one overlap, while the data analysis agent that matched two
                # of them never got scored. A defaulted agent_type now goes to the
                # scoring below, which still prefers it on a tie.
                if tools_ok and (chosen_deliberately or not required_caps):
                    if chosen_deliberately and required_caps and not overlaps:
                        # Naming an agent outright is a routing instruction; the
                        # capability list is a looser vocabulary that drifts from what
                        # agents declare. The instruction wins, but the disagreement is
                        # logged rather than hidden, because it is usually a planner
                        # using capability names no agent actually publishes.
                        logger.warning(
                            "Task %s names '%s' but declares capabilities %s, which "
                            "that agent does not publish (%s). Honouring the named "
                            "agent.", getattr(task, "task_id", "?"), agent_type,
                            sorted(required_caps), sorted(named.capabilities))
                    return named

        # 2. With no declared capabilities there is nothing to score against, so fall back
        #    to any agent that can run the required tools.
        if not required_caps:
            for agent in self.registry.get_all():
                if self._supports_tools(agent, required_tools):
                    return agent
            return None

        # 3. Capabilities were declared, so they must actually be met. An agent sharing no
        #    capability with the task is not eligible, however well its tools line up.

        best_agent = None
        best_score = 0  # 0 means "no capability in common" -> not eligible.
        for agent in self.registry.get_all():
            if not self._supports_tools(agent, required_tools):
                continue
            score = len(required_caps & resolve(agent.capabilities))
            if score > best_score:
                best_score = score
                best_agent = agent
            elif score == best_score and score > 0 and agent.agent_id == agent_type:
                # Equal fitness: the agent the plan named, even by default, breaks
                # the tie, so routing does not depend on registration order.
                best_agent = agent

        return best_agent
