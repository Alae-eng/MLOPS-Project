"""Repo-exploring agent (Member B): fills what the detectors can't see.

    from agent import run_agent
    result = run_agent("path/to/repo")
    result["detected"]   # detector dict + system_packages, env_vars, setup_steps
"""
from .loop import AGENT_MODEL, AGENT_PROMPT_VERSION, AgentInfraError, run_agent, settings

__all__ = ["AGENT_MODEL", "AGENT_PROMPT_VERSION", "AgentInfraError", "run_agent", "settings"]
