"""A finite turn (``chat -q``, ``-z``) delivers its own background completions before it ends.

A finite admission runs one turn and the run ends with it, so a ``notify_on_complete`` process
the model left running had no later turn to report into: the model was told it would be
notified, ended its turn, and the result was lost. When such a turn reaches a final answer while
processes it spawned with ``notify_on_complete`` still owe a completion, this gate blocks until
they publish it (bounded by ``terminal.oneshot_completion_wait_seconds`` and the run budget) and
returns the completion text, which the stop gates append as the next user row so the turn goes
on with the result. Other turns are untouched: their completions start a turn of their own.

A Kanban card's turn takes its background subagents' results the same way when
``delegation.independent_completions`` is on: one at a time, as each finishes, so the worker can start
the next independent piece while a slow one still runs. That wait has no allowance of its own: a child
is bounded by ``delegation.child_timeout_seconds`` and the stall monitor, as it is when joined. The rows
stay ``pending``: the owner settles them once the attempt has ended (``gateway.session_kanban``).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger("agent.conversation_loop")

# Waits per turn: a model that keeps starting jobs and ending its turn still ends the run.
_MAX_ROUNDS = 8

_STILL_RUNNING_NOTE = (
    "[IMPORTANT: this is a one-shot run: it ends when you give your final answer, and these "
    "background processes are still running after a {waited}s wait: {ids}. Their results will NOT "
    "reach you after that. Block on one with process_manage(action=\"wait\", session_id=..., "
    "timeout=...), kill the ones you no longer need, or give your final answer without them.]"
)


def _wait_seconds(agent: Any) -> float:
    """What is left of this turn's one completion allowance. The first wait fixes one deadline,
    ``terminal.oneshot_completion_wait_seconds`` from now (capped at the remaining ``--run-budget``);
    every later round waits only for the rest of it, so retries never restart the allowance."""
    from terminal_backends.process_registry import ProcessRegistry

    deadline = getattr(agent, "_finite_completion_deadline", None)
    if deadline is None:
        seconds = ProcessRegistry._oneshot_completion_wait_seconds()
        budget, started = getattr(agent, "run_budget_seconds", None), getattr(agent, "_run_budget_started_at", None)
        if budget and started:
            seconds = min(seconds, max(float(budget) - (time.time() - float(started)), 0.0))
        deadline = agent._finite_completion_deadline = time.monotonic() + max(seconds, 0.0)
    return max(deadline - time.monotonic(), 0.0)


def card_takes_helper_results() -> bool:
    """Whether this turn is a Kanban card's whose subagents run detached and report here one by one."""
    from agent.delegation_context import owned_kanban_task
    from agent.subagents.config import _get_independent_completions
    from tools.process_registry_wait_policy import finite_turn_delivers_completions

    return bool(owned_kanban_task()) and finite_turn_delivers_completions() and _get_independent_completions()


def _card_is_running() -> bool:
    """Whether this attempt still holds its card. An unreadable board counts as held: nothing is stopped on a guess."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing

    try:
        with connect_closing() as conn:
            return kb.goal_run_status(conn, os.environ["HERMES_KANBAN_TASK"],
                                      int(os.environ.get("HERMES_KANBAN_RUN_ID") or 0) or None) == "running"
    except Exception:  # health: allow BLE001 -- a locked board must not end a card's subagents
        logger.debug("card status unreadable at the stop gate", exc_info=True)
        return True


def _owns(evt: Any, owner: str, parent: str, home: str) -> bool:
    from terminal_backends.process_owner import same_profile

    if not isinstance(evt, dict):
        return False
    if evt.get("type") == "async_delegation":
        return bool(parent) and str(evt.get("parent_session_id") or "") == parent
    return (evt.get("type", "completion") == "completion" and str(evt.get("owner_task_id") or "") == owner
            and same_profile(str(evt.get("owner_home") or ""), home))


def _queued(registry, owner: str, parent: str) -> bool:
    from terminal_backends.process_owner import conversation_home

    queue, home = registry.completion_queue, conversation_home()
    with queue.mutex:
        return any(_owns(evt, owner, parent, home) for evt in queue.queue)


def _helper_parent(agent: Any) -> str:
    """The session id this card's subagents report to, or "" when it has none owed (or its card is closed)."""
    from agent.delegation_context import owned_kanban_task
    from agent.subagents.background import interrupt_for_session, owed_result_count
    from terminal_backends.process_registry import process_registry

    parent = str(getattr(agent, "session_id", "") or "")
    if not parent or not owned_kanban_task():
        return ""
    if not owed_result_count(parent_session_id=parent) and not _queued(process_registry, "", parent):
        return ""
    if not _card_is_running():
        interrupt_for_session(parent_session_id=parent, reason="the card was handed off")
        return ""
    return parent


def _wait_for_helper(agent: Any, registry, owner: str, parent: str) -> None:
    """Until a result for this turn is queued, a note for the worker arrives, or nothing is owed any more."""
    from agent.subagents.background import owed_result_count

    while (_can_continue_turn(agent) and not getattr(agent, "_pending_steer", None)
           and not _queued(registry, owner, parent) and owed_result_count(parent_session_id=parent)):
        time.sleep(0.5)


def _owned_completion_texts(registry, owner: str, parent: str = "") -> list[str]:
    """Take this turn's queued completion events off the queue (others go back) and render them."""
    from agent.completion_notices.awaiting import drained_for
    from agent.completion_notices.rendering import format_process_notification
    from terminal_backends.process_owner import conversation_home

    home = conversation_home()
    texts = []
    with drained_for(registry, lambda evt: _owns(evt, owner, parent, home)) as mine:
        for evt in mine:
            sid = str(evt.get("session_id") or "") if evt.get("type") != "async_delegation" else ""
            # The model already read this exit through wait/log/poll: a second copy is noise.
            if sid and registry._drain_should_skip(sid):
                continue
            if sid:
                registry._completion_consumed.add(sid)
            if text := format_process_notification(evt):
                texts.append(text)
    return texts


def _hold_owned_processes(registry, owner: str) -> None:
    """Reserve every notifying process this gate is about to wait on for the rest of the turn, so a
    gateway watcher never takes a completion the gate counted (one an earlier turn armed included)."""
    from gateway.session_finite import hold_for_finite_turn
    from terminal_backends.process_owner import started_in_this_profile

    with registry._lock:
        owned = [s for s in registry._running.values()
                 if s.owner_task_id == owner and s.notify_on_complete and started_in_this_profile(s)]
    for session in owned:
        hold_for_finite_turn(session)


def _can_continue_turn(agent: Any) -> bool:
    """Whether the agent loop will actually make another model call if this gate resumes it."""
    from agent.conversation_loop import _review_input_budget_exhausted
    from agent.iteration_budget import allows_another_model_call

    return (
        allows_another_model_call(agent, getattr(agent, "_api_call_count", 0))
        and not getattr(agent, "_interrupt_requested", False)
        and not _review_input_budget_exhausted(agent)
    )


def finite_completion_note(agent: Any, owner: Optional[str]) -> Optional[str]:
    """The completion text to resume a finite turn with, or None to let it end."""
    from tools.process_registry_wait_policy import finite_turn_delivers_completions

    rounds = getattr(agent, "_finite_completion_rounds", 0)
    if not owner or not finite_turn_delivers_completions():
        return None
    parent = _helper_parent(agent)
    if rounds >= _MAX_ROUNDS and not parent:
        return None
    if not _can_continue_turn(agent):
        # No model call would read it: leave it for the gateway watcher, which writes it into
        # the session once this turn ends, instead of consuming it here.
        return None
    from agent.completion_notices.awaiting import awaits_notification
    from agent.tool_executor import _run_with_activity_heartbeat
    from terminal_backends.process_owner import conversation_home
    from terminal_backends.process_registry import process_registry

    _hold_owned_processes(process_registry, owner)
    if parent:
        agent._emit_diagnostic_status("⏳ Waiting for the next subagent result")
        _run_with_activity_heartbeat(
            agent, "subagent result", lambda: _wait_for_helper(agent, process_registry, owner, parent))
        if not _can_continue_turn(agent):
            return None
        texts = _owned_completion_texts(process_registry, owner, parent)
        if note := getattr(agent, "_pending_steer", None) and agent._drain_pending_steer():
            texts.append(note)
        if texts:
            logger.info("card turn resumed with %d result(s)", len(texts))
            return "\n\n".join(texts)
    if rounds >= _MAX_ROUNDS or not awaits_notification(process_registry, [owner], conversation_home()):
        return None
    agent._finite_completion_rounds = rounds + 1
    # Deliver already-queued completions immediately instead of blocking behind a slow running sibling.
    texts = _owned_completion_texts(process_registry, owner)
    if texts:
        logger.info("finite turn resumed with %d already-queued background completion(s) (round %d)", len(texts), rounds + 1)
        return "\n\n".join(texts)
    seconds = _wait_seconds(agent)
    agent._emit_diagnostic_status("⏳ Waiting for background process completion before ending this one-shot run")
    # Under the tool heartbeat: a silent build outlasting agent.turn_liveness.timeout_s is still progress.
    # return_when="first" wakes on ANY owned job exiting so one slow sibling never starves a fast one.
    waited = _run_with_activity_heartbeat(
        agent, "background completion",
        lambda: process_registry.wait_for_pending_completions(owner, timeout=seconds, return_when="first"))
    if not _can_continue_turn(agent):
        # Interrupted (or budget crossed) during the wait: leave queued exits unconsumed for the watcher.
        return None
    texts = _owned_completion_texts(process_registry, owner)
    if texts:
        logger.info("finite turn resumed with %d background completion(s) (round %d)", len(texts), rounds + 1)
        return "\n\n".join(texts)
    if waited.get("timed_out") and not getattr(agent, "_finite_completion_timed_out", False):
        # Said once: a second timeout ends the turn rather than looping on a process that never exits.
        agent._finite_completion_timed_out = True
        return _STILL_RUNNING_NOTE.format(waited=round(seconds), ids=", ".join(waited["timed_out"]))
    return None
