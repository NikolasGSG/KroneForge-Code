"""Integration and unit tests for Batch 27: Formal Verification & Process-Reward MCTS Code Synthesis."""

from __future__ import annotations

import pytest

from krone.rag.algorithmic_kb_retriever import (
    AlgorithmicKBRetriever,
    AlgorithmicLemma,
)
from krone.specialists.codeprm_gvr_pipeline import (
    CodePrmGvrPipeline,
    GvrVerificationVerdict,
    CodePrmRolloutReport,
)
from krone.specialists.le_mcts_ensemble_router import (
    CandidateAction,
    EnsembleConsensusDecision,
    HeuristicSpecialistAgent,
    LeMctsEnsembleRouter,
    SpecialistRole,
)
from krone.models.rest_mcts_self_trainer import (
    AlgorithmicChallenge,
    DpoPreferencePair,
    RestMctsSelfTrainer,
    RolloutTrajectory,
    TrainingStepMetrics,
)
from krone.specialists.formal_spec_synthesizer import (
    FormalFramework,
    FormalSpecificationOutput,
    FormalSpecSynthesizer,
)


@pytest.mark.asyncio
async def test_algorithmic_kb_retriever_hybrid_query() -> None:
    """Verifies BM25 + dense hybrid retrieval over verified algorithmic lemma library."""
    retriever = AlgorithmicKBRetriever()

    # Query for binary search divide-and-conquer
    matches = await retriever.query("binary search sorted array divide and conquer", top_k=2)
    assert len(matches) > 0
    top_match = matches[0]
    assert "binary_search" in top_match.lemma.name or "DataStructures" in top_match.lemma.domain
    assert top_match.hybrid_score > 0.0

    # Query for number theory GCD
    gcd_matches = await retriever.query("euclidean gcd greatest common divisor modulo", top_k=1)
    assert len(gcd_matches) == 1
    assert "gcd" in gcd_matches[0].lemma.name.lower() or "numbertheory" in gcd_matches[0].lemma.domain.lower()

    # Test adding a custom formal lemma
    custom_lemma = AlgorithmicLemma(
        lemma_id="lemma-custom-prefix",
        name="segment_tree_associative_merge",
        formalism="Why3",
        domain="DataStructures",
        statement="forall a b: Monoid. merge(a, b) == a * b",
        proof_script="lemma assoc: forall x y z. merge(x, merge(y, z)) == merge(merge(x, y), z)",
        complexity_bound="O(log n)",
        tags=("segment_tree", "monoid"),
    )
    retriever.add_lemma(custom_lemma)
    queried = await retriever.query("segment tree monoid merge associative", top_k=1)
    assert len(queried) == 1
    assert queried[0].lemma.lemma_id == "lemma-custom-prefix"


@pytest.mark.asyncio
async def test_codeprm_gvr_pipeline_evaluation() -> None:
    """Tests stepwise CodePRM evaluation, GAE advantage estimation, and GVR verdicts."""
    pipeline = CodePrmGvrPipeline(gamma=0.99, gae_lambda=0.95)

    code_steps = [
        "pub fn binary_search(arr: &[i32], target: i32) -> Option<usize> {",
        "    let mut low = 0;",
        "    let mut high = arr.len();",
        "    while low < high",
        "        invariant low <= high",
        "    {",
        "        let mid = low + (high - low) / 2;",
        "        if arr[mid] == target { return Some(mid); }",
        "        else if arr[mid] < target { low = mid + 1; }",
        "        else { high = mid; }",
        "    }",
        "    None",
        "}",
    ]

    report: CodePrmRolloutReport = await pipeline.evaluate_rollout(
        code_steps,
        problem_spec="Binary search in sorted array",
        language="rust",
    )

    assert len(report.steps) == len(code_steps)
    assert report.cumulative_reward > 0.0
    assert isinstance(report.verdict, GvrVerificationVerdict)
    assert report.verdict.confidence > 0.5

    # Test advantage calculation
    for s in report.steps:
        assert isinstance(s.advantage_estimate, float)


@pytest.mark.asyncio
async def test_le_mcts_ensemble_router_consensus() -> None:
    """Verifies Leader-Expert MCTS ensemble router multi-armed bandit and consensus voting."""
    router = LeMctsEnsembleRouter(learning_rate_eta=0.3, exploration_gamma=0.1)

    initial_probs = router.get_probability_distribution()
    assert len(initial_probs) == 3
    assert abs(sum(initial_probs.values()) - 1.0) < 1e-4

    decision: EnsembleConsensusDecision = await router.select_and_vote(
        current_code="pub fn binary_search(arr: &[i32], target: i32) -> Option<usize> {",
        problem_spec="Binary search lower bound",
        depth=1,
    )

    assert isinstance(decision.selected_action, CandidateAction)
    assert decision.consensus_score > 0.0
    assert len(decision.all_candidates) == 3
    assert decision.agreement_ratio > 0.0

    # Test regret update
    router.update_regret(decision.selected_action.expert_id, 1.0)
    updated_probs = router.get_probability_distribution()
    assert updated_probs[decision.selected_action.expert_id] >= initial_probs[decision.selected_action.expert_id]


@pytest.mark.asyncio
async def test_rest_mcts_self_trainer_loop() -> None:
    """Tests ReST-MCTS* synthetic challenge synthesis, preference pairing, and DPO optimization."""
    trainer = RestMctsSelfTrainer(dpo_beta=0.1)

    challenges: list[AlgorithmicChallenge] = await trainer.generate_synthetic_challenges(count=2)
    assert len(challenges) == 2
    assert challenges[0].challenge_id.startswith("challenge-synth-")
    assert len(challenges[0].formal_preconditions) > 0

    # Create dummy rollouts: 1 passing formal verification, 1 failing
    cid = challenges[0].challenge_id
    trajectories = [
        RolloutTrajectory(
            trajectory_id="traj-1",
            challenge_id=cid,
            code="pub fn solve(arr: &[i32]) -> usize { proof_assert!(true); arr.len() }",
            passed_formal_verification=True,
            step_rewards=(0.8, 0.9),
            cumulative_reward=1.7,
            log_probs=(-0.1, -0.05),
        ),
        RolloutTrajectory(
            trajectory_id="traj-2",
            challenge_id=cid,
            code="pub fn solve(arr: &[i32]) -> usize { panic!(); }",
            passed_formal_verification=False,
            step_rewards=(-0.8, -0.9),
            cumulative_reward=-1.7,
            log_probs=(-0.5, -0.8),
        ),
    ]

    pairs: list[DpoPreferencePair] = await trainer.construct_dpo_preference_pairs(trajectories)
    assert len(pairs) == 1
    assert pairs[0].winning_code == trajectories[0].code
    assert pairs[0].losing_code == trajectories[1].code
    assert pairs[0].margin > 0.0

    metrics: TrainingStepMetrics = await trainer.compute_dpo_and_policy_gradient(pairs)
    assert metrics.iteration == 1
    assert metrics.dpo_loss > 0.0
    assert metrics.active_pairs_count == 1
    assert len(trainer.get_training_history()) == 1


@pytest.mark.asyncio
async def test_formal_spec_synthesizer_contracts() -> None:
    """Verifies Verus and Pearlite contract generation from natural language problem specs."""
    synthesizer = FormalSpecSynthesizer()

    # Test Verus contract synthesis
    verus_out: FormalSpecificationOutput = await synthesizer.synthesize_specifications(
        problem_description="Binary search for target value in strictly sorted array.",
        sample_tests=["assert_eq!(binary_search(&[1, 3, 5], 3), Some(1));"],
        existing_function_signature="pub fn binary_search(arr: &[i32], target: i32) -> Option<usize>",
        framework=FormalFramework.VERUS,
    )

    assert verus_out.target_framework == FormalFramework.VERUS
    assert verus_out.function_name == "binary_search"
    assert any("sorted" in p for p in verus_out.preconditions)
    assert any("result" in p for p in verus_out.postconditions)
    assert "requires" in verus_out.full_annotated_contract
    assert "ensures" in verus_out.full_annotated_contract

    # Test Pearlite contract synthesis
    pearlite_out: FormalSpecificationOutput = await synthesizer.synthesize_specifications(
        problem_description="Recursive euclidean algorithm for greatest common divisor.",
        sample_tests=["assert_eq!(gcd(48, 18), 6);"],
        existing_function_signature="pub fn gcd(a: u64, b: u64) -> u64",
        framework=FormalFramework.PEARLITE,
    )

    assert pearlite_out.target_framework == FormalFramework.PEARLITE
    assert pearlite_out.function_name == "gcd"
    assert "#[requires(" in pearlite_out.full_annotated_contract
    assert "#[ensures(" in pearlite_out.full_annotated_contract
