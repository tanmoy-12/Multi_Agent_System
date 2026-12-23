"""The MCP servers this project ships.

Each is a module with a ``__main__`` entry, run as a subprocess by the client:

    python -m multi_agent_brain.mcp.servers.github_server

They are deliberately not imported here. A server is a separate process, and
importing all five into the parent would pull in their dependencies for no
reason and make a syntax error in one of them break the whole package.
"""
