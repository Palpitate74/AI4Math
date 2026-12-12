"""Capstone LangGraph research agent state machine with branching, zero-leakage diagnostics,
structured retry feedback, early stopping, and immutable audit persistence.
"""
from __future__ import annotations

from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from .diagnostics import assert_zero_leakage
from .final_agent import (
    ProposalValidationError,
    apply_final_proposal,
    final_coordinate_proposal,
    final_diagnostic_proposal,
    request_final_model_proposal,
    validate_final_proposal,
)
from .final_experiment import (
    final_accepted_against,
    final_validation_summary,
    load_validation_record_for_gate,
    run_final_experiment,
)
from .final_models import FinalMethodConfig, canonical_method_dict, canonical_method_key
from .logging import persist_iteration, persist_model_event, read_iterations


class FinalAgentState(TypedDict, total=False):
    policy: str
    iteration_index: int
    iteration_id: str
    budget: int
    evaluated_count: int
    min_stop_evaluations: int
    best_method: dict[str, Any]
    best_experiment_id: str
    archive_ids: list[str]
    validation_split: str
    best_summary: dict[str, Any]
    archive: list[dict[str, Any]]
    history: list[dict[str, Any]]
    proposal: dict[str, Any]
    parent_method: dict[str, Any]
    candidate_method: dict[str, Any]
    candidate_canonical: dict[str, Any]
    candidate_experiment_id: str
    decision: dict[str, Any]
    model_traces: list[dict[str, Any]]
    proposal_attempts: list[dict[str, Any]]
    stopped: bool
    error: str
    record: dict[str, Any]


def _archive_map(archive: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["experiment_id"]: item for item in archive}


def _tried_canonical_keys(archive: list[dict[str, Any]], history: list[dict[str, Any]]) -> set[tuple]:
    keys: set[tuple] = set()
    for item in archive:
        keys.add(canonical_method_key(item["method"]))
    for h in history:
        if h.get("candidate_method"):
            keys.add(canonical_method_key(h["candidate_method"]))
    return keys


def inspect_diagnostics(state: FinalAgentState) -> FinalAgentState:
    best_summary = final_validation_summary(state["best_experiment_id"])
    assert_zero_leakage(best_summary["diagnostics"])
    archive: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for exp_id in state["archive_ids"]:
        if exp_id in seen_ids:
            continue
        seen_ids.add(exp_id)
        item = final_validation_summary(exp_id)
        assert_zero_leakage(item["diagnostics"])
        archive.append({
            "experiment_id": item["experiment_id"],
            "method": item["method"],
            "canonical_method": item["canonical_method"],
            "metrics": item["metrics"],
        })
    history = [
        {
            "iteration_index": r.get("iteration_index"),
            "status": r.get("status"),
            "proposal": r.get("proposal"),
            "candidate_method": r.get("candidate_method"),
            "candidate_experiment_id": r.get("candidate_experiment_id"),
            "decision": {
                k: v for k, v in (r.get("decision") or {}).items() if k != "candidate_slices"
            },
            "error": r.get("error"),
        }
        for r in read_iterations()
    ]
    return {"best_summary": best_summary, "archive": archive, "history": history}


def _resolve_and_check_proposal(
    raw: dict[str, Any],
    *,
    archive: list[dict[str, Any]],
    tried_keys: set[tuple],
    evaluated_count: int,
    min_stop_evaluations: int,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, bool]:
    proposal = validate_final_proposal(raw)
    if proposal.action == "stop":
        if evaluated_count < min_stop_evaluations:
            raise ProposalValidationError(
                "PREMATURE_STOP",
                f"Early stop is allowed only after at least {min_stop_evaluations} evaluated candidates "
                f"(currently {evaluated_count}). Propose an untried mathematical intervention instead.",
            )
        return proposal.model_dump(), None, None, True

    by_id = _archive_map(archive)
    parent_id = proposal.parent_experiment_id or ""
    if parent_id not in by_id:
        raise ProposalValidationError(
            "UNKNOWN_PARENT",
            f"parent_experiment_id '{parent_id}' is not in archive. Valid IDs: {sorted(by_id.keys())}.",
        )
    parent_cfg = FinalMethodConfig(**by_id[parent_id]["method"])
    candidate = apply_final_proposal(parent_cfg, proposal)
    if candidate.canonical_key() in tried_keys:
        raise ProposalValidationError(
            "DUPLICATE_CANONICAL",
            "Resulting canonical configuration was already evaluated in archive/history. "
            "Choose a genuinely untried combination or branch from another archive ID.",
        )
    return proposal.model_dump(), parent_cfg.to_dict(), candidate.to_dict(), False


def propose_hypothesis(state: FinalAgentState) -> FinalAgentState:
    archive = state["archive"]
    history = state["history"]
    tried = _tried_canonical_keys(archive, history)
    evaluated_count = int(state.get("evaluated_count", 0))
    min_stop = int(state.get("min_stop_evaluations", 4))
    traces: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    feedback: str | None = None
    max_attempts = 4 if state["policy"] == "api" else 2

    for attempt in range(1, max_attempts):
        try:
            if state["policy"] == "api":
                raw, trace = request_final_model_proposal(
                    best_summary=state["best_summary"],
                    archive=archive,
                    history=history,
                    iteration_index=state["iteration_index"],
                    budget=state["budget"],
                    evaluated_count=evaluated_count,
                    min_stop_evaluations=min_stop,
                    feedback=feedback,
                )
                trace["attempt"] = attempt
                traces.append(trace)
                persist_model_event(state["iteration_id"], state["iteration_index"], trace)
            elif state["policy"] == "diagnostic":
                raw = final_diagnostic_proposal(
                    best_summary=state["best_summary"],
                    archive=archive,
                    tried_keys=tried,
                    evaluated_count=evaluated_count,
                    min_stop_evaluations=min_stop,
                ).model_dump()
            elif state["policy"] == "coordinate":
                raw = final_coordinate_proposal(
                    best_summary=state["best_summary"],
                    tried_keys=tried,
                    evaluated_count=evaluated_count,
                    min_stop_evaluations=min_stop,
                ).model_dump()
            else:
                raise ValueError(f"unsupported capstone graph policy: {state['policy']}")

            prop_dict, parent_dict, cand_dict, is_stop = _resolve_and_check_proposal(
                raw,
                archive=archive,
                tried_keys=tried,
                evaluated_count=evaluated_count,
                min_stop_evaluations=min_stop,
            )
            attempts.append({"attempt": attempt, "status": "valid", "action": prop_dict["action"]})
            if is_stop:
                return {
                    "proposal": prop_dict,
                    "stopped": True,
                    "model_traces": traces,
                    "proposal_attempts": attempts,
                    "decision": {
                        "accepted": False,
                        "reason": "Stopped cleanly by agent after sufficient evaluations.",
                        "current_metrics": state["best_summary"]["metrics"],
                    },
                }
            return {
                "proposal": prop_dict,
                "parent_method": parent_dict,
                "candidate_method": cand_dict,
                "candidate_canonical": canonical_method_dict(cand_dict),
                "stopped": False,
                "model_traces": traces,
                "proposal_attempts": attempts,
            }
        except ProposalValidationError as exc:
            feedback = f"[{exc.code}] {exc.safe_message}"
            attempts.append({
                "attempt": attempt,
                "status": "invalid",
                "error_code": exc.code,
                "feedback": exc.safe_message,
            })
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            error = f"Model request failed: {type(exc).__name__}; HTTP status={code}. No fallback was run."
            return {"error": error, "model_traces": traces, "proposal_attempts": attempts}

    return {
        "error": "No valid untried proposal after bounded validation retries.",
        "model_traces": traces,
        "proposal_attempts": attempts,
    }


def validate_proposal_node(state: FinalAgentState) -> FinalAgentState:
    tried = _tried_canonical_keys(state["archive"], state["history"])
    _, _, cand_dict, is_stop = _resolve_and_check_proposal(
        state["proposal"],
        archive=state["archive"],
        tried_keys=tried,
        evaluated_count=int(state.get("evaluated_count", 0)),
        min_stop_evaluations=int(state.get("min_stop_evaluations", 4)),
    )
    if is_stop or cand_dict is None:
        return {"stopped": True}
    return {"candidate_method": cand_dict, "candidate_canonical": canonical_method_dict(cand_dict)}


def run_allowed_experiment(state: FinalAgentState) -> FinalAgentState:
    if state["validation_split"] != "final_validation":
        raise ValueError("capstone agent executor is final_validation-only")
    method = FinalMethodConfig(**state["candidate_method"])
    label = f"val-agent-{state['iteration_index']}-{method.loss_family}-{uuid4().hex[:8]}"
    record = run_final_experiment(method, state["validation_split"], label=label, persist=True)
    return {"candidate_experiment_id": record["experiment_id"]}


def evaluate_decision(state: FinalAgentState) -> FinalAgentState:
    best_gate = load_validation_record_for_gate(state["best_experiment_id"])
    cand_gate = load_validation_record_for_gate(state["candidate_experiment_id"])
    accepted, reason = final_accepted_against(best_gate, cand_gate)
    return {
        "decision": {
            "accepted": accepted,
            "reason": reason,
            "best_experiment_id": state["best_experiment_id"],
            "current_metrics": best_gate["metrics"],
            "candidate_metrics": cand_gate["metrics"],
        }
    }


def persist_iteration_node(state: FinalAgentState) -> FinalAgentState:
    if state.get("error"):
        status = "error"
    elif state.get("stopped"):
        status = "stopped"
    else:
        status = "evaluated"
    decision = state.get(
        "decision",
        {"accepted": False, "reason": state.get("error", "No experiment executed")},
    )
    record = persist_iteration({
        "iteration_id": state["iteration_id"],
        "iteration_index": state["iteration_index"],
        "policy": state["policy"],
        "status": status,
        "input_best_experiment_id": state["best_experiment_id"],
        "parent_experiment_id": (state.get("proposal") or {}).get("parent_experiment_id"),
        "candidate_experiment_id": state.get("candidate_experiment_id"),
        "proposal": state.get("proposal"),
        "candidate_method": state.get("candidate_method"),
        "candidate_canonical": state.get("candidate_canonical"),
        "decision": decision,
        "model_traces": state.get("model_traces", []),
        "proposal_attempts": state.get("proposal_attempts", []),
        "error": state.get("error"),
    })
    output: FinalAgentState = {"record": record, "decision": decision}
    if decision.get("accepted") and state.get("candidate_experiment_id"):
        output.update(
            best_method=state["candidate_method"],
            best_experiment_id=state["candidate_experiment_id"],
        )
    return output


def _audited_node(name: str, node):
    def execute(state: FinalAgentState) -> FinalAgentState:
        try:
            return node(state)
        except Exception as exc:
            safe = f"{name} failed: {type(exc).__name__}"
            return {"error": safe, "decision": {"accepted": False, "reason": safe}}
    return execute


def _route_after_propose(state: FinalAgentState) -> str:
    if state.get("error"):
        return "error"
    if state.get("stopped"):
        return "stop"
    return "valid"


def build_final_graph():
    graph = StateGraph(FinalAgentState)
    nodes = [
        ("inspect_diagnostics", inspect_diagnostics),
        ("propose_hypothesis", propose_hypothesis),
        ("validate_proposal", validate_proposal_node),
        ("run_allowed_experiment", run_allowed_experiment),
        ("evaluate_decision", evaluate_decision),
        ("persist_iteration", persist_iteration_node),
    ]
    for name, fn in nodes:
        graph.add_node(name, fn if name == "persist_iteration" else _audited_node(name, fn))

    graph.add_edge(START, "inspect_diagnostics")
    graph.add_conditional_edges(
        "inspect_diagnostics",
        lambda s: "error" if s.get("error") else "valid",
        {"error": "persist_iteration", "valid": "propose_hypothesis"},
    )
    graph.add_conditional_edges(
        "propose_hypothesis",
        _route_after_propose,
        {"error": "persist_iteration", "stop": "persist_iteration", "valid": "validate_proposal"},
    )
    graph.add_conditional_edges(
        "validate_proposal",
        _route_after_propose,
        {"error": "persist_iteration", "stop": "persist_iteration", "valid": "run_allowed_experiment"},
    )
    graph.add_conditional_edges(
        "run_allowed_experiment",
        lambda s: "error" if s.get("error") else "valid",
        {"error": "persist_iteration", "valid": "evaluate_decision"},
    )
    graph.add_edge("evaluate_decision", "persist_iteration")
    graph.add_edge("persist_iteration", END)
    return graph.compile()


def run_final_iteration(
    *,
    policy: str,
    iteration_index: int,
    budget: int,
    evaluated_count: int,
    best_method: FinalMethodConfig,
    best_experiment_id: str,
    archive_ids: list[str],
    validation_split: str = "final_validation",
    min_stop_evaluations: int = 4,
) -> FinalAgentState:
    if policy not in {"api", "diagnostic", "coordinate"}:
        raise ValueError(f"unsupported capstone policy: {policy}")
    if validation_split != "final_validation":
        raise ValueError("capstone agent cannot run held-out splits")
    if any(r["iteration_index"] == iteration_index for r in read_iterations()):
        raise RuntimeError("Iteration index already has an authoritative decision; recover summary first")
    return build_final_graph().invoke({
        "policy": policy,
        "iteration_index": iteration_index,
        "iteration_id": f"iteration-{iteration_index}-{uuid4().hex}",
        "budget": budget,
        "evaluated_count": evaluated_count,
        "min_stop_evaluations": min_stop_evaluations,
        "best_method": best_method.to_dict(),
        "best_experiment_id": best_experiment_id,
        "archive_ids": list(archive_ids),
        "validation_split": validation_split,
    })
