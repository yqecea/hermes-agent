"""What the subagents of a card's dead attempt reported reaches the next attempt, once, as a comment on the card."""
from contextlib import closing

import pytest

from agent.subagents import background
from gateway.session_kanban import settle_subagent_result
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect


@pytest.fixture
def attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_HOME", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(name, raising=False)
    with closing(connect()) as conn:
        task_id = kb.create_task(conn, title="Card", assignee="default")
        kb.recompute_ready(conn)
        run_id = kb.claim_task(conn, task_id).current_run_id
    settled = []
    monkeypatch.setattr(background, "claim_completion_delivery", lambda *a: True)
    monkeypatch.setattr(background, "complete_completion_delivery", lambda *a: settled.append("complete"))
    monkeypatch.setattr(background, "defer_completion_delivery", lambda *a: settled.append("defer"))
    return {"db": str(kb.kanban_db_path()), "task_id": task_id, "run_id": run_id}, settled


EVENT = {"type": "async_delegation", "delegation_id": "deleg_1", "parent_session_id": "dead", "session_key": "", "goal": "g",
         "status": "completed", "summary": "PIECE DONE", "dispatched_at": 1.0, "completed_at": 2.0}


def _end(context, outcome, status):
    with closing(connect()) as conn, kb.write_txn(conn):
        conn.execute("UPDATE task_runs SET ended_at=1, outcome=?, status=? WHERE id=?", (outcome, outcome, context["run_id"]))
        conn.execute("UPDATE tasks SET status=?, current_run_id=NULL WHERE id=?", (status, context["task_id"]))


def _comments(context):
    with closing(connect()) as conn:
        return [c.body for c in kb.list_comments(conn, context["task_id"])]


def test_a_running_attempt_keeps_its_result(attempt):
    context, settled = attempt
    assert settle_subagent_result(context, EVENT) is False
    assert settled == ["defer"] and not _comments(context)


def test_a_dead_attempts_result_is_put_on_the_card_once(attempt):
    context, settled = attempt
    _end(context, "crashed", "ready")
    assert settle_subagent_result(context, EVENT) is True
    assert settle_subagent_result(context, EVENT) is True, "a lost ledger write offers the row again"
    [body] = _comments(context)
    assert "PIECE DONE" in body and "deleg_1" in body and settled == ["complete", "complete"]


@pytest.mark.parametrize("outcome,status", [("completed", "done"), ("blocked", "blocked")])
def test_a_handed_on_card_gets_no_late_copy(attempt, outcome, status):
    context, settled = attempt
    _end(context, outcome, status)
    assert settle_subagent_result(context, EVENT) is True
    assert settled == ["complete"] and not _comments(context)
