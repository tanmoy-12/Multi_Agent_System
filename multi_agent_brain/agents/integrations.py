"""Consulting an MCP server because the task referred to something in it.

A tool nothing calls is a claim the system cannot back, and five MCP gateways
with no caller would be exactly that. The question is what makes an agent
decide to call one, and the answer here is deliberately not "ask a model".

People name things precisely when they mean them. ``ENG-412`` is a Jira issue
and nothing else. ``#platform-team`` is a Slack channel. ``github.com/x/y`` is
a repository. A path under a base URL the operator declared is a call to that
API. These are unambiguous references, and matching them is a regex, not a
judgement -- so the lookup is deterministic, costs no model call, and cannot
hallucinate a repository that was never mentioned.

What comes back is *context*, not an answer: records an agent folds into its
own evidence, each carrying where it came from, so a claim built on it can be
traced the way a claim built on a web page is. Nothing here writes anything
anywhere, and the refusal when a server is not configured is passed through
whole, because "set JIRA_BASE_URL in .env" is a useful thing for a person to
read and a useless thing to paraphrase.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: Most servers consulted for one task, and most references per server. A task
#: that mentions forty issue keys is not a reason to make forty calls.
MAX_SERVERS = 3
MAX_REFERENCES = 3

# ---------------------------------------------------------------------------
# what counts as naming something
# ---------------------------------------------------------------------------

#: github.com/owner/repo, with or without a scheme and with anything after it.
_GITHUB_URL = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*)",
    re.IGNORECASE)

#: A bare owner/repo. Far too loose on its own -- it matches "and/or" and any
#: file path -- so it is only consulted when the text also says what it is.
_BARE_REPO = re.compile(r"\b([A-Za-z0-9][\w.-]{1,38})/([A-Za-z0-9][\w.-]{1,99})\b")
_REPO_WORD = re.compile(r"\b(repo|repos|repository|repositories|github)\b",
                        re.IGNORECASE)

#: Anything that looks like a link, bare hostname included, so the loose
#: pattern below never reads a fragment out of the middle of one.
_ANY_LINK = re.compile(r"(?:https?://|(?:www\.)?[\w.-]+\.(?:com|org|io|net|"
                       r"dev|ai|co)/)\S*", re.IGNORECASE)

#: Word pairs that are a slash between two words, not an owner and a repo.
#: "and/or" is the one that actually turned up.
_NOT_A_REPO = {"and/or", "or/and", "either/or", "input/output", "i/o",
               "read/write", "n/a", "w/o", "km/h", "he/she", "his/her",
               "they/them", "ca/browser", "tcp/ip", "client/server",
               "yes/no", "true/false", "pass/fail", "before/after"}

#: A Jira key: letters, then a dash, then digits. ``COVID-19`` and ``UTF-8``
#: match this shape too, so a short list of known false friends is excluded.
_JIRA_KEY = re.compile(r"\b([A-Z][A-Z0-9]{1,9})-(\d{1,6})\b")
_NOT_JIRA = {"COVID", "UTF", "ISO", "RFC", "SHA", "AES", "RSA", "IPV", "MP",
             "H", "GPT", "LLAMA", "PEP", "CVE", "ASCII", "X", "Y", "Z"}

#: A Slack channel reference. At least one letter is required, so "#412" --
#: which is how everybody writes an issue number -- is not read as a channel.
_SLACK_CHANNEL = re.compile(
    r"(?<![\w/])#(?=[a-z0-9_-]*[a-z])([a-z0-9][a-z0-9_-]{1,79})\b")

#: Words that mean the repository the work is happening in.
_THIS_REPO = re.compile(
    r"\b(this (?:repo|repository|project|codebase)|the (?:repo|repository|"
    r"codebase|working tree)|our (?:repo|repository|codebase)|git history|"
    r"recent commits|last commit|what changed|uncommitted|unstaged)\b",
    re.IGNORECASE)


def _tool(context: Any, tool_id: str):
    return next((t for t in (getattr(context, "available_tools", None) or [])
                 if getattr(t, "tool_id", "") == tool_id), None)


def _text_of(*texts: str) -> str:
    return " ".join(t for t in texts if t)


# ---------------------------------------------------------------------------
# finding the references
# ---------------------------------------------------------------------------


def github_repos(*texts: str) -> List[str]:
    """Every ``owner/repo`` the text names, in the order it names them."""
    blob = _text_of(*texts)
    found: List[str] = []

    for owner, repo in _GITHUB_URL.findall(blob):
        # A URL can carry .git, and a trailing dot is punctuation.
        name = repo.rstrip(".").removesuffix(".git")
        if name and name.lower() not in ("orgs", "settings", "features"):
            found.append(f"{owner}/{name}")

    if _REPO_WORD.search(blob):
        # Every URL is cut out first. Left in, the bare pattern reads
        # "github.com/pallets" and "langchain/tree" out of the middle of a
        # link that was already matched properly above.
        remainder = _ANY_LINK.sub(" ", blob)
        remainder = _GITHUB_URL.sub(" ", remainder)
        for owner, repo in _BARE_REPO.findall(remainder):
            repo = repo.rstrip(".")
            # A path, a date and a fraction all match the bare shape; a repo
            # name does not end in a file extension, and an owner is a user or
            # an organisation, never a hostname.
            if re.search(r"\.(py|js|ts|md|json|csv|txt|yml|yaml|html|pdf)$",
                         repo, re.IGNORECASE):
                continue
            if "." in owner or owner[0].isdigit():
                continue
            if f"{owner}/{repo}".lower() in _NOT_A_REPO:
                continue
            found.append(f"{owner}/{repo}")

    return list(dict.fromkeys(found))[:MAX_REFERENCES]


def jira_keys(*texts: str) -> List[str]:
    blob = _text_of(*texts)
    keys = [f"{project}-{number}"
            for project, number in _JIRA_KEY.findall(blob)
            if project not in _NOT_JIRA]
    return list(dict.fromkeys(keys))[:MAX_REFERENCES]


def slack_channels(*texts: str) -> List[str]:
    blob = _text_of(*texts)
    return list(dict.fromkeys(_SLACK_CHANNEL.findall(blob)))[:MAX_REFERENCES]


def mentions_this_repository(*texts: str) -> bool:
    return bool(_THIS_REPO.search(_text_of(*texts)))


def declared_api_paths(*texts: str) -> List[str]:
    """URLs in the text that fall under a base the operator declared.

    Only a declared base counts. An arbitrary URL is ``web_fetch``'s business
    and goes through its net guard; this is for the company's own API, which
    needs the token the operator configured for it.
    """
    try:
        from ..mcp.servers.http_server import allowed_bases
    except ImportError:  # pragma: no cover
        return []
    bases = allowed_bases()
    if not bases:
        return []
    blob = _text_of(*texts)
    found = [url for url in re.findall(r"https?://[^\s\"'<>)\]]+", blob)
             if any(url.startswith(base) for base in bases)]
    return list(dict.fromkeys(found))[:MAX_REFERENCES]


# ---------------------------------------------------------------------------
# consulting
# ---------------------------------------------------------------------------


async def _ask(tool, action: str, arguments: Dict[str, Any],
               reference: str, notes: List[str]) -> Optional[Dict[str, Any]]:
    """One call, with every failure turned into a note rather than an exception."""
    try:
        outcome = await tool({"action": action, "arguments": arguments})
    except Exception as exc:  # noqa: BLE001 - an integration must not fail a task
        notes.append(f"{tool.tool_id}.{action} raised "
                     f"{type(exc).__name__}: {exc}")
        return None
    if not isinstance(outcome, dict):
        return None
    if outcome.get("error"):
        # The server's own words. "Set JIRA_BASE_URL in .env" is actionable;
        # "the integration failed" is not.
        notes.append(f"{tool.tool_id}: {outcome['error']}")
        return None
    return {"server": tool.tool_id, "action": action, "reference": reference,
            "data": outcome}


async def gather_context(context: Any, *texts: str,
                         servers: Sequence[str] = ()) -> Tuple[
                             List[Dict[str, Any]], List[str]]:
    """Consult whatever the task actually named.

    Returns ``(records, notes)``. ``records`` is what was found, each tagged
    with the server and the reference that caused the lookup. ``notes`` is
    everything worth telling the person: a server that is not configured, one
    that would not start, a reference that turned out not to exist.

    ``servers`` narrows which gateways may be consulted; the default is all of
    them that the task has been given.
    """
    allowed = set(servers) if servers else None
    records: List[Dict[str, Any]] = []
    notes: List[str] = []

    def permitted(tool_id: str) -> bool:
        return allowed is None or tool_id in allowed

    consulted = 0

    # -- GitHub: the repository's own facts, then its README ---------------
    github = _tool(context, "github") if permitted("github") else None
    repos = github_repos(*texts) if github else []
    if github and repos:
        consulted += 1
        for repo in repos:
            found = await _ask(github, "get_repo", {"repo": repo}, repo, notes)
            if found is None:
                continue
            records.append(found)
            readme = await _ask(github, "get_readme", {"repo": repo}, repo,
                                notes)
            if readme is not None:
                records.append(readme)

    # -- Jira: the issue, with its comments --------------------------------
    jira = _tool(context, "jira") if permitted("jira") else None
    keys = jira_keys(*texts) if jira else []
    if jira and keys and consulted < MAX_SERVERS:
        consulted += 1
        for key in keys:
            found = await _ask(jira, "get_issue", {"key": key}, key, notes)
            if found is not None:
                records.append(found)

    # -- Slack: what the channel has been saying ---------------------------
    slack = _tool(context, "slack") if permitted("slack") else None
    channels = slack_channels(*texts) if slack else []
    if slack and channels and consulted < MAX_SERVERS:
        consulted += 1
        for channel in channels:
            found = await _ask(slack, "read_channel",
                               {"channel": channel, "limit": 50},
                               f"#{channel}", notes)
            if found is not None:
                records.append(found)

    # -- A declared internal API -------------------------------------------
    http = _tool(context, "http_api") if permitted("http_api") else None
    urls = declared_api_paths(*texts) if http else []
    if http and urls and consulted < MAX_SERVERS:
        consulted += 1
        for url in urls:
            found = await _ask(http, "http_get", {"path": url}, url, notes)
            if found is not None:
                records.append(found)

    if records:
        logger.info("consulted %d MCP record(s) from %s", len(records),
                    ", ".join(sorted({r["server"] for r in records})))
    return records, notes


async def repository_state(context: Any, *texts: str,
                           repo: Optional[str] = None) -> Tuple[
                               List[Dict[str, Any]], List[str]]:
    """What the local git repository looks like right now.

    Called when a task talks about *this* codebase rather than a named one.
    Three reads -- the branch and what is dirty, the recent commits, and the
    shape of the uncommitted change -- which together are what a person would
    look at before touching anything.
    """
    git = _tool(context, "git")
    if git is None:
        return [], []
    if repo is None and not mentions_this_repository(*texts):
        return [], []

    arguments: Dict[str, Any] = {"repo": repo} if repo else {}
    records: List[Dict[str, Any]] = []
    notes: List[str] = []

    status = await _ask(git, "git_status", dict(arguments), repo or "the "
                        "working tree", notes)
    if status is None:
        # Not a repository, or git is missing. Both are ordinary and neither
        # is worth a second and third failing call.
        return records, notes
    records.append(status)

    for action, extra in (("git_log", {"limit": 10}),
                          ("git_diff", {"stat_only": True})):
        found = await _ask(git, action, {**arguments, **extra},
                           repo or "the working tree", notes)
        if found is not None:
            records.append(found)
    return records, notes


def as_sources(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Integration records as citable sources.

    A fact from a repository or an issue tracker should be attributable the
    same way a fact from a web page is, or the grounding guards cannot tell
    the difference between evidence and invention.
    """
    sources: List[Dict[str, Any]] = []
    for record in records:
        data = record.get("data") or {}
        server, action = record.get("server"), record.get("action")
        url = data.get("url") or data.get("path") or ""
        if server == "github":
            title = f"GitHub: {record.get('reference')}"
            if action == "get_readme":
                title += " (README)"
        elif server == "jira":
            title = f"Jira {record.get('reference')}: {data.get('summary', '')}"
        elif server == "slack":
            title = f"Slack {record.get('reference')}"
        else:
            title = f"{server}: {record.get('reference')}"
        sources.append({
            "title": title.strip(),
            "url": url if isinstance(url, str) else "",
            "origin": f"mcp:{server}.{action}",
            "reference": record.get("reference"),
        })
    return sources
