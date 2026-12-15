"""Consume existing assessment pointers once, after ordinary source validation.

These pointers express the planner's unverified claims, never source authority or
semantic support. Only the normal prepared, completely scored pool can supply a
candidate. No retrieval, model call, or additional database read happens here.
"""

from dataclasses import dataclass
from hashlib import sha256

from lib.llm.turn_context import current_turn
from lib.retrieval.evidence import SourceEvidence

from .rag_coverage import CoverageAssessment, SupportReference
from .rag_planner_leads import LEAD_POLICY, EvidenceLead, evidence_leads_enabled
from .rag_preservation_config import ranking_hint_enabled
from .rag_selection import support_scores_usable

POLICY = "assessment-support-hints-v1"


def support_hints_enabled():
    return ranking_hint_enabled("RAG_SELECTION_SUPPORT_HINTS_ENABLED")


def _ranking_controls():
    from apps.documents.services.chunk_search_rank_policy import controls

    return tuple(sorted(controls().items()))


@dataclass(frozen=True, slots=True)
class _Hints:
    query_sha256: str
    runtime: object
    budget: object
    authorization: object
    turn: object
    frozen: object
    representation: object
    dense_manifest: str | None
    ranking_controls: tuple
    references: tuple[tuple[SupportReference | EvidenceLead, SourceEvidence], ...]
    lead_policy: bool


def _take_hints(runtime):
    with runtime.hint_lock:
        record = getattr(runtime, "_selection_support_hints", None)
        runtime._selection_support_hints = None
        return record


def _bind_selection_hints(runtime, question, assessment, sources, results):
    """Snapshot exact original views; retain no caller-provided source priority."""
    from apps.documents.services.source_loading import current_source_runtime

    from .rag_action_tools import source_views
    from .rag_recovery_origins import origin_lock

    with origin_lock(runtime):
        if _take_hints(runtime) is not None or type(assessment) is not CoverageAssessment:
            return None
        use_leads = bool(assessment.leads) and evidence_leads_enabled()
        if not use_leads and not support_hints_enabled():
            return None
        pointers = assessment.leads if use_leads else assessment.support
        frozen = getattr(runtime, "_frozen_retrieval_scope", None)
        turn = current_turn()
        if (current_source_runtime() is not runtime or not runtime.budget.can_publish()
                or (turn is not None and turn.budget is not runtime.budget)
                or frozen is None or not 1 <= len(pointers) <= (2 if use_leads else 4)
                or not 1 <= len(assessment.requested_aspects) <= 4):
            return None
        views = source_views(results) if sources is None else tuple(sources)
        references = []
        for ref in pointers:
            if type(ref) is not (EvidenceLead if use_leads else SupportReference):
                return None
            if ((not use_leads and ref.aspect not in assessment.requested_aspects)
                    or any(type(v) is not int for v in (ref.chunk_id, ref.start, ref.end))):
                return None
            matching = tuple(source for source in views if type(source) is SourceEvidence
                and source.chunk_id == ref.chunk_id and source.source_fingerprint == ref.source_fingerprint
                and 0 <= ref.start < ref.end <= len(source.text))
            if len(matching) != 1:
                return None
            references.append((ref, matching[0]))
        record = _Hints(sha256(question.encode()).hexdigest(), runtime, runtime.budget,
            runtime.authorization, turn, frozen, frozen.representation,
            getattr(frozen.dense, "manifest_sha256", None), _ranking_controls(), tuple(references), use_leads)
        with runtime.hint_lock:
            runtime._selection_support_hints = record
        return record


def bind_selection_hints(runtime, question, assessment, sources=None, *, results=()):
    from apps.documents.services.representation_contracts import SourceScopeUnavailable
    from lib.evidence_observation import publish

    try:
        record = _bind_selection_hints(runtime, question, assessment, sources, results)
    except SourceScopeUnavailable:
        # A timed-out worker can still be unwinding. Use ordinary selection.
        record = None
    policy = LEAD_POLICY if record and record.lead_policy else POLICY
    publish("selection_support_hints", {"stage": "bound", "policy": policy,
        "references": len(record.references) if record else 0})
    return record


def clear_selection_hints(runtime, record):
    """An abandoned/custom handoff cannot leave hints for a later selection."""
    if record is None:
        return
    with runtime.hint_lock:
        if getattr(runtime, "_selection_support_hints", None) is record:
            runtime._selection_support_hints = None


def _consume_selection_hints(runtime, prepared, pool, question):
    """Join all exact pointers or use ordinary selection; never refill evidence."""
    from apps.documents.services.source_loading import current_source_runtime

    if runtime is None:
        return ()
    record = _take_hints(runtime)
    if type(record) is not _Hints:
        return ()
    with runtime.lock:
        frozen = getattr(runtime, "_frozen_retrieval_scope", None)
        if (not (evidence_leads_enabled() if record.lead_policy else support_hints_enabled())
                or current_source_runtime() is not runtime or record.runtime is not runtime
                or record.budget is not runtime.budget or record.authorization is not runtime.authorization
                or record.turn is not current_turn() or record.frozen is not frozen
                or (record.turn is not None and record.turn.budget is not record.budget)
                or frozen is None or record.representation is not frozen.representation
                or record.dense_manifest != getattr(frozen.dense, "manifest_sha256", None)
                or record.ranking_controls != _ranking_controls()
                or record.query_sha256 != sha256(question.encode()).hexdigest()
                or not runtime.budget.can_publish() or prepared.fallback_reason is not None
                or not support_scores_usable(prepared.candidates, prepared.score_status)):
            return ()
        rows = {c.chunk_id: c for c in prepared.candidates}
        acquired_ids = [row.get("chunk_id", row.get("i")) for row in pool.rows]
        if (len(rows) != len(prepared.candidates) or len(set(acquired_ids)) != len(acquired_ids)
                or set(rows) != set(acquired_ids)):
            return ()
        grouped = {}
        for ref, original in record.references:
            candidate = rows.get(ref.chunk_id)
            evidence = candidate.prepared_evidence if candidate is not None else None
            if (evidence is None or evidence.source != original
                    or candidate.doc_id != original.document_id
                    or candidate.chunk_number != original.chunk_number
                    or candidate.source_fingerprint != original.source_fingerprint
                    or not any(span.chunk_id == ref.chunk_id
                        and span.source_fingerprint == ref.source_fingerprint
                        and span.start <= ref.start < ref.end <= span.end for span in evidence.spans)):
                return ()
            grouped.setdefault(ref.chunk_id, []).append(ref)
        return tuple((rows[pk], tuple(dict.fromkeys(refs))) for pk, refs in grouped.items())


def consume_selection_hints(runtime, prepared, pool, question):
    from lib.evidence_observation import publish

    hints = _consume_selection_hints(runtime, prepared, pool, question)
    policy = LEAD_POLICY if hints and isinstance(hints[0][1][0], EvidenceLead) else POLICY
    publish("selection_support_hints", {"stage": "accepted", "policy": policy,
        "references": sum(len(refs) for _, refs in hints), "candidates": len(hints)})
    return hints
