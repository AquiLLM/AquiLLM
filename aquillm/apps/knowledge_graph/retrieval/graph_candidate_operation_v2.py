"""Native-only V2 pool: full fresh authority at both ends, no intermediate positives."""

from copy import copy
from dataclasses import fields, is_dataclass

from lib.graph_failure_observation import safe_graph_failure

from apps.documents.models import TextChunk as TextChunk
from apps.documents.services.chunk_search_scope import (
    current_scope as current_scope,
)
from apps.documents.services.chunk_search_scope import (
    validate_requested_authorization,
)
from apps.documents.services.chunk_search_source_operation import (
    _closed_header as _closed_header,
)
from apps.documents.services.graph_admission_adapter import (
    captured_admission as captured_admission,
)
from apps.documents.services.graph_admission_adapter import (
    deferred_baseline,
    order_graph_pool,
)
from apps.documents.services.graph_admission_adapter import (
    observe_published_graph as observe_published_graph,
)
from apps.documents.services.graph_admission_seeds import validate_final_native_seeds
from apps.documents.services.source_deadline import (
    source_preparation_scope as source_preparation_scope,
)
from apps.documents.services.source_deadline import (
    source_remaining_ms as source_remaining_ms,
)
from apps.documents.services.source_loading import (
    bounded_source_database as bounded_source_database,
)

from .closed_graph_attempt_v2 import (
    _capture_closed_graph_attempt,
    _ClosedGraphLimited,
    _graph_observations,
)
from .graph_candidate_stage_v2 import _GraphSourceStage as _GraphSourceStage
# The closed graph attempt calls this through its captured operation owner.
from .graph_failure_observations_v2 import limit_observations as _limit_observations  # noqa: F401
from .production_runtime import (
    _NATIVE_GRAPH_RUN_V2 as _NATIVE_GRAPH_RUN_V2,
)
from .production_runtime import (
    ProductionHybridBranchRuntime as ProductionHybridBranchRuntime,
)


def _settings_values(settings):
    return (
        {f.name: getattr(settings, f.name) for f in fields(settings)}
        if is_dataclass(settings)
        else vars(settings)
    )


def _same_references(captured, current):
    return all(a is b for a, b in zip(captured, current, strict=True))


def _try_closed_graph_pool(
    snapshot, query, authorization, dependencies, *, diagnostics, fallback
):
    from apps.documents.services.hybrid_graph_deadline import graph_rerank_reserve_ms

    attempt = _capture_closed_graph_attempt(
        snapshot, query, authorization, dependencies, diagnostics=diagnostics
    )
    if attempt is None:
        return None
    outcome = attempt.run(downstream_reserve_ms=graph_rerank_reserve_ms())
    if outcome.kind == "success":
        return outcome.pool, outcome.diagnostics
    if outcome.kind == "invalid":
        return (), outcome.diagnostics
    pool, observation = fallback(admit_deferred=outcome.admit_deferred)
    failure = safe_graph_failure(outcome.diagnostics.get("graph_failure"))
    if failure is not None:
        observation = {**observation, "graph_failure": failure}
    reason = outcome.diagnostics.get("graph_failure_reason")
    if type(reason) is str and reason in {"deadline", "frontier_budget"}:
        keys = ("graph_failure_reason", "graph_coverage_v2", "frontier_budget",
                "frontier_invocations")
        observation = {**observation, **{
            key: outcome.diagnostics[key] for key in keys if key in outcome.diagnostics
        }}
    return pool, observation


def _run_closed_graph(
    stage, snapshot, query, authorization, graph, settings, deadline, check,
    diagnostics, admission, *, native_closure=False,
):
    from apps.documents.services.chunk_search_scoped_rows import _retain_dense
    from apps.documents.services.hybrid_graph_v2 import bounded_pool_v2
    from apps.knowledge_graph.resolution.vocabulary_authority import validate_ready

    from .graph_evidence_repository_v2 import _load_selection_inputs_v2
    from .graph_hydration_operation_v2 import _hydrate_closed_selection_rows
    from .graph_runtime_contracts_v2 import GraphRuntimeEnvelopeV2
    from .graph_runtime_execution_v2 import _execute_captured_graph_v2
    from .graph_runtime_v2 import _run_graph_v2
    from .frontier_ranking_validation_v2 import CONSUMED_POLICY, POLICY
    from .ready_materialization_v2 import _materialize_closed_rows, _validate_closed_captured_selection
    from .ready_scope_repository_v2 import _select_closed_ready_scope_v2
    from .ready_scope_v2 import graph_selection_digest_v2

    scope, budget = stage.scope, stage.budget
    stage.failure_phase = "authorization"
    validate_requested_authorization(stage.runtime, authorization, snapshot.documents)
    stage.initial_keys = frozenset(scope.validate())
    baseline, _ = stage.current(tuple(snapshot.baseline_candidates), stage.initial_keys)
    baseline = tuple(
        row for row in baseline if row.doc_id in scope.requested_document_ids
    )
    stage.failure_phase = "ready_scope"
    selected = _select_closed_ready_scope_v2(
        authorization=scope.authorization,
        settings=settings,
        representation_snapshot=scope.representation,
        requested_document_ids=scope.requested_document_ids,
    )
    check()
    runtime = copy(graph)
    runtime.authorization = scope.authorization
    seed_validation = (
        stage.seed_validation(snapshot, check, runtime=runtime, selected=selected)
        if admission is not None
        else None
    )
    native = seed_validation is not None and seed_validation._native_metadata is not None
    acquisition_policy = CONSUMED_POLICY if native else POLICY

    def hydrate(*, selected, pairs, runtime, document_codec, deadline):
        check()
        for group in selected.groups:
            validate_ready(group.scope, scope.authorization)
        rows, fingerprints = _hydrate_closed_selection_rows(
            selected=selected,
            pairs=pairs,
            runtime=runtime,
            scope=scope,
            codec=graph.codec,
            document_codec=document_codec,
            deadline=deadline,
            stage=stage,
            admission=admission,
        )
        stage.fingerprints(fingerprints)
        check()
        return rows

    def load(**kwargs):
        return _load_selection_inputs_v2(**kwargs, hydrate=hydrate)

    def execute(**kwargs):
        return _execute_captured_graph_v2(**kwargs, selected=selected, hydrate=load,
            seed_validation=seed_validation, acquisition_policy=acquisition_policy,
        )
    stage.failure_phase = "graph_execution"
    envelope = _run_graph_v2(
        query=query,
        runtime=runtime,
        authorization=scope.authorization,
        representation_snapshot=scope.representation,
        budget=budget,
        settings=settings,
        deadline=deadline,
        baseline=snapshot,
        requested_document_ids=scope.requested_document_ids,
        execute=execute,
        acquisition_policy=acquisition_policy,
    )
    stage.failure_phase = "graph_result"
    if (
        type(envelope) is not GraphRuntimeEnvelopeV2
        or envelope.selection is not selected
    ):
        raise ValueError("V2 replaced captured selection")
    envelope.__post_init__()
    observations = _graph_observations(
        envelope.handoff.coverage, envelope.frontier_invocation
    )
    try:
        check()
    except _ClosedGraphLimited as exc:
        if type(exc) is not _ClosedGraphLimited:
            raise
        raise _ClosedGraphLimited(
            exc.reason,
            coverage=envelope.handoff.coverage,
            invocation=envelope.frontier_invocation,
        ) from None
    if native_closure and not envelope.handoff.candidates:
        for reason in ("deadline", "frontier_budget"):
            if reason in envelope.handoff.coverage.reasons:
                raise _ClosedGraphLimited(
                    reason,
                    coverage=envelope.handoff.coverage,
                    invocation=envelope.frontier_invocation,
                )
    stage.failure_phase = "materialization"
    rows = _materialize_closed_rows(
        selected=selected,
        refs=envelope.handoff.candidates,
        authorization=scope.authorization,
        codec=graph.codec,
        stage=stage,
    )
    if native_closure:
        check()
    if len(rows) != len(envelope.handoff.candidates) or any(
        row.doc_id not in scope.requested_document_ids for row in rows
    ):
        raise ValueError("V2 final materialization lost exact authority")
    stage.failure_phase = "source_revalidation"
    current, _ = stage.current(rows, stage.initial_keys)
    if current != rows:
        raise ValueError("V2 evidence changed after selection hydration")
    baseline_ids = {row.pk for row in baseline}
    stage.failure_phase = "baseline_top_up"
    if native_closure and admission is not None and any(row.pk not in baseline_ids for row in rows):
        from apps.documents.services.graph_admission_adapter import native_deferred_baseline

        baseline = native_deferred_baseline(admission, stage, baseline, check)
    else:
        baseline = deferred_baseline(admission, stage, baseline)
    combined = baseline + tuple(
        row for row in rows if row.pk not in {b.pk for b in baseline}
    )
    stage.failure_phase = "pool_ordering"
    ordered = order_graph_pool(
        snapshot,
        combined,
        query=query,
        scope=stage.staged,
        graph_authority=graph_selection_digest_v2(selected),
        graph_policy=envelope.handoff.algorithm_signature,
        preserved_ranks={
            "graph_v2": tuple((row.pk, rank) for rank, row in enumerate(rows, 1))
        },
    )
    ordered = bounded_pool_v2(ordered, baseline)
    stage.failure_phase = "authority_revalidation"
    _validate_closed_captured_selection(
        selected=selected,
        authorization=scope.authorization,
        settings=settings,
        codec=graph.codec,
    )
    stage.failure_phase = "seed_revalidation"
    keys = stage.initial_keys & set(scope.validate())
    stage.final_keys = frozenset(keys)
    validate_final_native_seeds(snapshot, keys)
    stage.failure_phase = "final_source_validation"
    final, valid_fts = stage.current(ordered, keys)
    final = tuple(_retain_dense(final, stage.staged, keys, valid_fts))
    if final != ordered:
        raise ValueError("V2 final source fence changed")
    check()
    added = len(({row.pk for row in final} & {row.pk for row in rows}) - baseline_ids)
    observations = {**diagnostics("hit" if added else "miss", added), **observations}
    if admission is not None:
        observations["source_admission"] = {
            **admission.diagnostics(),
            "graph_selected": len(rows),
            "graph_novel_selected": added,
        }
    selected_pks = tuple(
        dict.fromkeys(row.pk for row in rows if row.pk in {r.pk for r in final})
    )
    return (final, observations), final, selected_pks
