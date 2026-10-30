"""Integration and unit tests for Batch 32: Zero-Trust Hardware Confidential Computing & OpenMLS."""

from __future__ import annotations

import pytest

from krone.security.confidential_vm_orchestrator import (
    ConfidentialVmOrchestrator,
    ConfidentialVmType,
    EnclaveLaunchPolicy,
)
from krone.security.memtrust_forgetting_governor import (
    MemoryDomain,
    MemTrustForgettingGovernor,
    VerifiableForgettingCertificate,
)
from krone.models.confidential_kv_router import (
    AttestedKvNode,
    ConfidentialKvRouter,
    KvRoutingDecision,
    TeeHardwareEnclave,
    WorkspaceConfidentialityTier,
)
from krone.security.ebpf_tetragon_syscall_guard import (
    EbpfTetragonSyscallGuard,
    SyscallEnforcementAction,
    SyscallEvent,
    SyscallVerdict,
)
from krone.specialists.zero_trust_compliance_auditor import (
    ComplianceAuditReport,
    ComplianceStatus,
    ZeroTrustComplianceAuditor,
)


@pytest.mark.asyncio
async def test_confidential_vm_orchestrator_lifecycle_and_attestation() -> None:
    """Verifies confidential VM allocation, launch measurement, attestation, and termination."""
    orchestrator = ConfidentialVmOrchestrator()

    # 1. Enclave allocation under strict zero-trust policy
    policy = EnclaveLaunchPolicy(
        vm_type=ConfidentialVmType.AMD_SEV_SNP,
        vcpu_count=4,
        memory_mb=2048,
        require_attestation=True,
        allow_debug=False,
    )
    enclave = await orchestrator.provision_enclave(policy)

    assert enclave.vm_type == ConfidentialVmType.AMD_SEV_SNP
    assert enclave.state == "LAUNCHED"
    assert len(enclave.measurement_pcr) == 64

    # 2. Hardware attestation
    nonce = b"CHALLENGE_NONCE_32_BYTES_0000000"
    quote = await orchestrator.attest_enclave(enclave.instance_id, nonce)
    assert quote["is_valid"] is True
    assert quote["platform"] == "amd_sev_snp"
    assert enclave.state == "ATTESTED"

    # 3. Reject debuggable enclave
    debug_policy = EnclaveLaunchPolicy(
        vm_type=ConfidentialVmType.INTEL_TDX,
        allow_debug=True,
    )
    with pytest.raises(ValueError, match="Zero-trust invariant violated"):
        await orchestrator.provision_enclave(debug_policy)

    # 4. Terminate and verify cleanup
    terminated = await orchestrator.terminate_enclave(enclave.instance_id)
    assert terminated is True
    assert orchestrator.get_enclave(enclave.instance_id) is None


@pytest.mark.asyncio
async def test_memtrust_forgetting_governor_crypto_shredding() -> None:
    """Verifies cryptographic key erasure (crypto-shredding) and verifiable forgetting proof."""
    governor = MemTrustForgettingGovernor()

    doc_id = "doc_financial_audit_2026"
    doc_key = b"EPHEMERAL_AES_GCM_SHRED_KEY_32B"
    fragments = ["frag_001", "frag_002", "frag_003"]

    governor.register_memory_shard(doc_id, doc_key, fragments)
    assert not governor.is_shredded(doc_id)

    # Execute verifiable forgetting
    cert: VerifiableForgettingCertificate = await governor.execute_verifiable_forgetting(
        target_identifier=doc_id,
        domain=MemoryDomain.LANCEDB_EMBEDDINGS,
    )

    assert cert.target_identifier == doc_id
    assert cert.domain == MemoryDomain.LANCEDB_EMBEDDINGS
    assert len(cert.affected_fragments) == 3
    assert governor.is_shredded(doc_id)

    # Verify certificate cryptographic authenticity
    assert governor.verify_certificate(cert) is True


@pytest.mark.asyncio
async def test_confidential_kv_router_attestation_gating() -> None:
    """Verifies prefix dispatching to attested hardware TEE pools and rejection of untrusted nodes."""
    router = ConfidentialKvRouter(max_quote_age_seconds=300.0)

    import time
    now_ms = int(time.time() * 1000)

    # Node A: Hardware AMD SEV-SNP node
    router.register_node(
        AttestedKvNode(
            node_id="node_sev_snp_1",
            enclave_type=TeeHardwareEnclave.AMD_SEV_SNP,
            measurement_digest="a" * 64,
            quote_timestamp_ms=now_ms - 1000,
            is_attested=True,
            ip_endpoint="10.100.0.1:8443",
            available_vram_mb=81920,
        )
    )

    # Node B: Standard untrusted commodity node
    router.register_node(
        AttestedKvNode(
            node_id="node_commodity_2",
            enclave_type=TeeHardwareEnclave.STANDARD_UNTRUSTED,
            measurement_digest="b" * 64,
            quote_timestamp_ms=now_ms - 2000,
            is_attested=False,
            ip_endpoint="10.100.0.2:8443",
            available_vram_mb=40960,
        )
    )

    # 1. Confidential Enterprise routing -> strictly resolves to SEV-SNP node
    dec_conf: KvRoutingDecision = await router.route_prefix(
        prefix_hash="prefix_classified_prompt_tokens",
        confidentiality_tier=WorkspaceConfidentialityTier.CONFIDENTIAL_ENTERPRISE,
    )
    assert dec_conf.target_node_id == "node_sev_snp_1"
    assert dec_conf.is_confidential_path is True

    # 2. Public routing -> permits any node
    dec_pub: KvRoutingDecision = await router.route_prefix(
        prefix_hash="prefix_open_source_docs",
        confidentiality_tier=WorkspaceConfidentialityTier.PUBLIC,
    )
    assert dec_pub.target_node_id == "node_sev_snp_1"


@pytest.mark.asyncio
async def test_ebpf_tetragon_syscall_guard_interception() -> None:
    """Verifies eBPF interception of escape-vector syscalls (ptrace, unshare) and capability audits."""
    guard = EbpfTetragonSyscallGuard(default_enforcement=SyscallEnforcementAction.BLOCK_AND_KILL)

    # 1. Benign read syscall
    benign_event = SyscallEvent(
        pid=1234,
        process_comm="cargo",
        syscall_name="read",
        arguments={"fd": 3, "count": 1024},
        capabilities=["CAP_NET_BIND_SERVICE"],
    )
    verdict_benign: SyscallVerdict = await guard.evaluate_syscall(benign_event)
    assert verdict_benign.is_blocked is False

    # 2. Prohibited ptrace syscall
    dangerous_event = SyscallEvent(
        pid=5678,
        process_comm="malicious_probe",
        syscall_name="ptrace",
        arguments={"request": 16, "pid": 1},
        capabilities=[],
    )
    verdict_danger: SyscallVerdict = await guard.evaluate_syscall(dangerous_event)
    assert verdict_danger.is_blocked is True
    assert verdict_danger.action_taken == SyscallEnforcementAction.BLOCK_AND_KILL
    assert len(guard.get_intercepted_verdicts()) == 1


@pytest.mark.asyncio
async def test_zero_trust_compliance_auditor_full_audit() -> None:
    """Verifies continuous compliance verification across MLS epochs, TEE freshness, and Creusot proofs."""
    auditor = ZeroTrustComplianceAuditor(max_tee_quote_age_s=300.0)

    import time
    now_ms = int(time.time() * 1000)

    # 1. Compliant baseline scenario
    report_ok: ComplianceAuditReport = await auditor.run_compliance_audit(
        mls_current_epoch=5,
        active_tee_quotes=[{"node_id": "node_01", "timestamp_ms": now_ms - 2000}],
        audit_log_verified=True,
        discharged_formal_obligations=14,
        undischarged_formal_obligations=0,
    )
    assert report_ok.overall_status == ComplianceStatus.COMPLIANT
    assert report_ok.audit_chain_intact is True
    assert report_ok.creusot_obligations_discharged is True
    assert len(report_ok.findings) == 0

    # 2. Non-compliant scenario (tampered audit chain & undischarged proofs)
    report_fail: ComplianceAuditReport = await auditor.run_compliance_audit(
        mls_current_epoch=0,
        active_tee_quotes=[{"node_id": "node_02", "timestamp_ms": now_ms - 500_000}],
        audit_log_verified=False,
        discharged_formal_obligations=10,
        undischarged_formal_obligations=3,
    )
    assert report_fail.overall_status == ComplianceStatus.NON_COMPLIANT
    assert len(report_fail.findings) >= 3
    subsystems_flagged = [f.subsystem for f in report_fail.findings]
    assert "OpenMLS" in subsystems_flagged
    assert "Audit DB" in subsystems_flagged
    assert "Formal Verification" in subsystems_flagged
