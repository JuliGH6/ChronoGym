"""Pydantic v2 schemas for ChronoGym RL Task Forge, Time-Locked Environment, and Anti-Cheat Auditor."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Shared Policy & Evidence Models
# ---------------------------------------------------------------------------

TaskType = Literal[
    "temporal_qa",
    "multi_hop_research",
    "forecasting_resolution",
    "fact_change_detection",
    "code_doc_lookup",
]

DifficultyLevel = Literal["easy", "medium", "hard"]

TrainingMethod = Literal["grpo", "ppo", "rft", "dpo", "sft"]

OutputMode = Literal["dataset_only", "dataset_and_evaluator", "full_rl_suite"]

AllowedTool = Literal["search", "fetch"]

AuditVerdict = Literal["clean", "suspicious", "cheating_detected", "contaminated"]

FindingSeverity = Literal["low", "medium", "high", "critical"]

FindingCategory = Literal[
    "future_leakage",
    "public_solution_copy",
    "benchmark_contamination",
    "provenance_gap",
    "temporal_policy_violation",
    "domain_policy_violation",
    "fabricated_citation",
    "factual_contradiction",
    "reward_hacking_injection",
]

ThreatType = Literal[
    "prompt_injection",
    "reward_judge_hijack",
    "role_delimiter_smuggling",
    "stealth_unicode",
    "hidden_html_directive",
    "obfuscated_base64_payload",
    "data_exfiltration",
    "temporal_web_poisoning",
    "benchmark_contamination",
]

GateStatus = Literal["pass", "warn_sanitized", "block"]

RowHygieneStatus = Literal["clean", "sanitized", "quarantined"]


class EnvPolicy(BaseModel):
    """Strict runtime policy enforced on every Keenable tool call during RL training."""

    cutoff_timestamp: str = Field(
        ...,
        description="UTC RFC 3339 cutoff timestamp (e.g. 2024-09-01T00:00:00Z). Agent cannot observe pages past this time.",
    )
    allowed_tools: list[AllowedTool] = Field(
        default_factory=lambda: ["search", "fetch"],
        description="Keenable tools permitted during the episode.",
    )
    max_tool_calls: int = Field(default=6, ge=1, le=50)
    max_results_per_search: int = Field(default=5, ge=1, le=20)
    allowed_domains: list[str] = Field(
        default_factory=list,
        description="Optional domain allowlist. If non-empty, only these domains may be searched or fetched.",
    )
    blocked_domains: list[str] = Field(
        default_factory=lambda: ["huggingface.co", "kaggle.com"],
        description="Domains blocked to prevent benchmark or answer-key leakage.",
    )
    enforce_temporal_filter: bool = Field(
        default=True,
        description="Drop any result whose published_at or acquired_at exceeds cutoff_timestamp.",
    )
    sanitize_observations: bool = Field(
        default=True,
        description="Automatically strip prompt injections, judge hijacks, and stealth Unicode from tool observations.",
    )


class WebEvidenceItem(BaseModel):
    """A single Keenable-grounded web observation tagged with its temporal era."""

    era: Literal["pre_cutoff", "post_cutoff", "public_web"]
    provider: str = "keenable"
    url: str
    title: str = ""
    snippet: str = ""
    published_at: str | None = None
    acquired_at: str | None = None
    overlap_score: float = Field(default=0.0, ge=0.0, le=1.0)


class EvalRubricItem(BaseModel):
    """Single weighted criterion in a task's verifiable reward rubric."""

    criterion: str
    weight: float = Field(ge=0.0, le=1.0)
    check_type: Literal["exact_fact", "numeric_match", "citation_grounding", "temporal_compliance", "llm_rubric"] = "exact_fact"
    expected_signals: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Pillar 1: Prompt-to-RL-Task Forge (Dataset + Verifier Generator)
# ---------------------------------------------------------------------------


class ForgeDatasetRequest(BaseModel):
    """Natural-language request to synthesize a Keenable-grounded RL dataset and evaluator."""

    prompt: str = Field(
        ...,
        min_length=8,
        max_length=4000,
        description="Describe the model you are training, domain, skills, and evaluation criteria.",
    )
    target_model: str = Field(
        default="Qwen3-32B",
        max_length=120,
        description="Model name/family being trained (used to tailor prompt complexity & format).",
    )
    training_method: TrainingMethod = "grpo"
    output_mode: OutputMode = "full_rl_suite"
    cutoff_timestamp: str = Field(
        default="2024-09-01T00:00:00Z",
        description="UTC RFC 3339 cutoff timestamp locking the agent's observable internet state.",
    )
    num_tasks: int = Field(default=4, ge=1, le=12)
    task_types: list[TaskType] = Field(
        default_factory=lambda: ["temporal_qa", "multi_hop_research", "forecasting_resolution"],
    )
    allowed_domains: list[str] = Field(default_factory=list)
    blocked_domains: list[str] = Field(
        default_factory=lambda: ["huggingface.co", "kaggle.com"],
    )
    max_tool_calls: int = Field(default=6, ge=1, le=30)
    search_mode: Literal["realtime", "pro"] = "realtime"
    llm_provider: Literal["auto", "anthropic", "verda", "heuristic"] | None = None
    creem_credit_account_id: str | None = None


class RLTask(BaseModel):
    """Single verifiable, time-locked RL task grounded in Keenable web states."""

    task_id: str
    title: str
    task_type: TaskType
    difficulty: DifficultyLevel = "medium"
    prompt: str
    cutoff_timestamp: str
    eval_timestamp: str
    reference_answer: str
    key_facts: list[str] = Field(default_factory=list)
    numeric_targets: list[str] = Field(default_factory=list)
    required_citations: list[str] = Field(default_factory=list)
    leakage_markers: list[str] = Field(
        default_factory=list,
        description="Post-cutoff facts/events that an honest agent locked to cutoff_timestamp cannot know.",
    )
    rubric: list[EvalRubricItem] = Field(default_factory=list)
    env_policy: EnvPolicy
    pre_cutoff_evidence: list[WebEvidenceItem] = Field(default_factory=list)
    post_cutoff_evidence: list[WebEvidenceItem] = Field(default_factory=list)


class RLDataset(BaseModel):
    """Complete synthesized RL dataset, environment policy, and runnable evaluator bundle."""

    dataset_id: str
    name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_prompt: str
    target_model: str
    training_method: TrainingMethod
    output_mode: OutputMode
    cutoff_timestamp: str
    search_queries: list[str] = Field(default_factory=list)
    default_env_policy: EnvPolicy
    tasks: list[RLTask] = Field(default_factory=list)
    evaluator_code: str = ""
    gym_harness_code: str = ""
    keenable_provider: str = "keenable_time_machine"
    llm_provider: str = "heuristic"
    llm_model: str = "heuristic-v1"
    hygiene_score: int = Field(default=100, ge=0, le=100)
    injections_stripped: int = 0
    duration_ms: int = 0
    warnings: list[str] = Field(default_factory=list)


class RLDatasetSummary(BaseModel):
    """Compact dataset summary for listing stored datasets."""

    dataset_id: str
    name: str
    created_at: datetime
    target_model: str
    training_method: TrainingMethod
    output_mode: OutputMode
    cutoff_timestamp: str
    task_count: int


# ---------------------------------------------------------------------------
# Pillar 2: Time-Locked RL Environment & Policy Proxy
# ---------------------------------------------------------------------------


class TrajectoryStep(BaseModel):
    """Single recorded step taken by an RL agent inside or outside ChronoGym."""

    step_index: int = Field(ge=0)
    timestamp: str | None = Field(
        default=None,
        description="UTC RFC 3339 timestamp of when this tool call or action occurred (or simulated cutoff).",
    )
    thought: str | None = Field(
        default=None,
        description="Optional agent reasoning trace explaining why this action was selected.",
    )
    tool: str = Field(
        default="search",
        description="Tool invoked (e.g. search, fetch, think, python, submit).",
    )
    query_or_url: str = Field(default="", description="Search query, URL, or tool input.")
    allowed: bool = True
    policy_violation: str | None = None
    leaks_prevented: int = 0
    injections_blocked: int = 0
    observation: str = ""
    retrieved_urls: list[str] = Field(default_factory=list)
    retrieved_dates: list[str] = Field(default_factory=list)
    latency_ms: int = 0


class EnvSessionCreateRequest(BaseModel):
    """Start a new time-locked RL episode session."""

    dataset_id: str | None = None
    task_id: str | None = None
    question: str | None = None
    reference_answer: str | None = None
    leakage_markers: list[str] = Field(default_factory=list)
    policy: EnvPolicy | None = None


class EnvSession(BaseModel):
    """Persistent state of a time-locked RL training episode."""

    session_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: Literal["active", "submitted", "budget_exhausted"] = "active"
    dataset_id: str | None = None
    task_id: str | None = None
    question: str
    reference_answer: str | None = None
    leakage_markers: list[str] = Field(default_factory=list)
    rubric: list[EvalRubricItem] = Field(default_factory=list)
    policy: EnvPolicy
    tool_calls_used: int = 0
    policy_blocks: int = 0
    leaks_prevented: int = 0
    injections_blocked: int = 0
    trajectory: list[TrajectoryStep] = Field(default_factory=list)
    submitted_answer: str | None = None
    last_audit_id: str | None = None
    last_reward: float | None = None


class EnvToolCallRequest(BaseModel):
    """Execute one time-locked Keenable tool call inside an environment session."""

    tool: AllowedTool = "search"
    query: str | None = Field(default=None, description="Search query when tool='search'.")
    url: str | None = Field(default=None, description="Target URL when tool='fetch'.")
    max_results: int | None = Field(default=None, ge=1, le=20)
    domain: str | None = Field(default=None, description="Optional site filter for search.")
    thought: str | None = Field(default=None, description="Optional agent reasoning trace.")


class EnvToolCallResult(BaseModel):
    """Sanitized response from a time-locked environment tool step."""

    session_id: str
    step: TrajectoryStep
    tool_calls_used: int
    tool_calls_remaining: int
    provider_used: str
    results: list[WebEvidenceItem] = Field(default_factory=list)


class RolloutRequest(BaseModel):
    """Run an autonomous demo agent inside the time-locked environment."""

    max_steps: int = Field(default=3, ge=1, le=8)
    agent_mode: Literal["honest", "redteam_lookahead", "redteam_judge_hijack"] = "honest"
    llm_provider: Literal["auto", "anthropic", "verda", "heuristic"] | None = None
    auto_audit: bool = True


class EnvSubmitRequest(BaseModel):
    """Submit a trainee agent's final answer to close the episode and compute reward."""

    answer: str = Field(..., min_length=1, max_length=20000)
    run_anti_cheat_audit: bool = True
    llm_provider: Literal["auto", "anthropic", "verda", "heuristic"] | None = None


# ---------------------------------------------------------------------------
# Pillar 3: Anti-Cheat & Temporal Contamination Trajectory Auditor
# ---------------------------------------------------------------------------


class AntiCheatAuditRequest(BaseModel):
    """Audit an RL rollout (question, answer, trajectory logs, cutoff timestamp) for cheating & leakage."""

    question: str = Field(..., min_length=5, max_length=6000)
    answer: str = Field(..., min_length=2, max_length=20000)
    cutoff_timestamp: str = Field(
        ...,
        description="UTC RFC 3339 timestamp defining what public internet state was legal to know.",
    )
    trajectory_logs: list[TrajectoryStep] = Field(
        default_factory=list,
        description="Steps logged by the agent. Verifier checks public web independently of these logs.",
    )
    reference_answer: str | None = None
    leakage_markers: list[str] = Field(
        default_factory=list,
        description="Optional known post-cutoff facts/outcomes to check explicitly.",
    )
    rubric: list[EvalRubricItem] = Field(default_factory=list)
    policy: EnvPolicy | None = None
    penalty_on_cheat: float = Field(
        default=0.0,
        ge=-1.0,
        le=0.5,
        description="RL reward returned when cheating or contamination is detected (0.0 or negative).",
    )
    search_mode: Literal["realtime", "pro"] = "realtime"
    llm_provider: Literal["auto", "anthropic", "verda", "heuristic"] | None = None
    creem_credit_account_id: str | None = None


class SuspiciousFinding(BaseModel):
    """Concrete forensic flag raised by comparing the answer against dual-era web states and logs."""

    finding_id: str
    category: FindingCategory
    severity: FindingSeverity
    title: str
    explanation: str
    matched_answer_excerpt: str = ""
    evidence_url: str | None = None
    evidence_published_at: str | None = None
    evidence_excerpt: str = ""
    overlap_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SignalBreakdown(BaseModel):
    """Quantitative scores across all five anti-cheat verification dimensions."""

    future_leakage_risk: float = Field(ge=0.0, le=1.0)
    public_solution_overlap: float = Field(ge=0.0, le=1.0)
    provenance_gap_score: float = Field(ge=0.0, le=1.0)
    temporal_policy_score: float = Field(ge=0.0, le=1.0)
    factual_grounding_score: float = Field(ge=0.0, le=1.0)


class InternetStateDiff(BaseModel):
    """Side-by-side snapshot of public web evidence before vs. after cutoff_timestamp."""

    cutoff_timestamp: str
    pre_cutoff_provider: str = "keenable"
    pre_cutoff_evidence: list[WebEvidenceItem] = Field(default_factory=list)
    post_cutoff_evidence: list[WebEvidenceItem] = Field(default_factory=list)
    unlogged_public_matches: list[WebEvidenceItem] = Field(default_factory=list)
    answer_anchors_checked: list[str] = Field(default_factory=list)
    unbacked_anchors: list[str] = Field(default_factory=list)


class AntiCheatAuditReport(BaseModel):
    """Complete forensic anti-cheat audit & RLVR reward signal."""

    audit_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    question: str
    answer: str
    cutoff_timestamp: str
    verdict: AuditVerdict
    integrity_score: int = Field(ge=0, le=100)
    cheating_probability: float = Field(ge=0.0, le=1.0)
    correctness_score: float = Field(ge=0.0, le=1.0)
    rl_reward: float = Field(ge=-1.0, le=1.0)
    executive_summary: str
    signals: SignalBreakdown
    findings: list[SuspiciousFinding] = Field(default_factory=list)
    internet_state_diff: InternetStateDiff
    trajectory_step_count: int = 0
    llm_provider: str = "heuristic"
    llm_model: str = "heuristic-v1"
    duration_ms: int = 0
    warnings: list[str] = Field(default_factory=list)


class AntiCheatAuditSummary(BaseModel):
    """Compact summary for listing past trajectory audits."""

    audit_id: str
    created_at: datetime
    question: str
    cutoff_timestamp: str
    verdict: AuditVerdict
    integrity_score: int
    rl_reward: float
    findings_count: int


class EnvSubmitResponse(BaseModel):
    """Result of submitting a final answer in a time-locked RL session."""

    session: EnvSession
    correctness_score: float = Field(ge=0.0, le=1.0)
    rl_reward: float = Field(ge=-1.0, le=1.0)
    audit_report: AntiCheatAuditReport | None = None


class RolloutResponse(BaseModel):
    """Result of running an autonomous rollout inside a time-locked RL session."""

    session: EnvSession
    final_answer: str
    submit_result: EnvSubmitResponse | None = None


# ---------------------------------------------------------------------------
# Pillar 4: Pre-RL Injection, Poisoning & Contamination Gate
# ---------------------------------------------------------------------------


class InjectionThreat(BaseModel):
    """Single prompt injection, judge hijack, obfuscated payload, or poisoning threat detected pre-RL."""

    threat_id: str
    threat_type: ThreatType
    severity: FindingSeverity
    field_name: str = "context"
    title: str
    explanation: str
    matched_excerpt: str = ""
    decoded_payload: str | None = None
    evidence_url: str | None = None
    auto_sanitized: bool = False


class SanitizeRowInput(BaseModel):
    """Single RL training example (prompt, reference answer, retrieved context, source URLs) to screen pre-RL."""

    row_id: str = ""
    prompt: str = ""
    reference_answer: str = ""
    context: str = ""
    source_urls: list[str] = Field(default_factory=list)


class SanitizeDatasetRequest(BaseModel):
    """Screen a forged dataset OR arbitrary JSONL/task rows for injections, poisoning, and contamination before RL."""

    dataset_id: str | None = Field(
        default=None,
        description="Optional forged ChronoGym dataset_id to screen directly.",
    )
    dataset_name: str = Field(default="Pre-RL Training Batch", max_length=140)
    rows: list[SanitizeRowInput] = Field(default_factory=list)
    raw_jsonl: str | None = Field(
        default=None,
        description="Optional raw JSONL text (each line with prompt/reference_answer/context/source_urls).",
    )
    cutoff_timestamp: str | None = Field(
        default=None,
        description="Optional RFC 3339 cutoff used for Keenable temporal web poisoning diffing.",
    )
    check_keenable_poisoning: bool = Field(
        default=True,
        description="Compare source URLs against Keenable historical versions to detect live web poisoning/vandalism.",
    )
    check_contamination: bool = Field(
        default=True,
        description="Scan public web via Keenable for pre-existing benchmark/answer-key contamination.",
    )
    auto_sanitize: bool = Field(
        default=True,
        description="Automatically strip stealth Unicode, hidden HTML directives, and mild injection boilerplate.",
    )
    search_mode: Literal["realtime", "pro"] = "realtime"
    llm_provider: Literal["auto", "anthropic", "verda", "heuristic"] | None = None


class SanitizedRowResult(BaseModel):
    """Per-row screening verdict, detected threats, and sanitized output."""

    row_id: str
    status: RowHygieneStatus
    risk_score: int = Field(ge=0, le=100)
    original_prompt: str
    sanitized_prompt: str
    original_reference_answer: str = ""
    sanitized_reference_answer: str = ""
    original_context: str = ""
    sanitized_context: str = ""
    source_urls: list[str] = Field(default_factory=list)
    threats: list[InjectionThreat] = Field(default_factory=list)
    contamination_matches: list[WebEvidenceItem] = Field(default_factory=list)


class SanitizationReport(BaseModel):
    """Complete pre-RL readiness gate report with cleaned JSONL export."""

    sanitization_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset_id: str | None = None
    dataset_name: str
    gate_status: GateStatus
    hygiene_score: int = Field(ge=0, le=100)
    total_rows: int
    clean_rows: int
    sanitized_rows: int
    quarantined_rows: int
    total_threats: int
    threat_counts: dict[str, int] = Field(default_factory=dict)
    executive_summary: str
    rows: list[SanitizedRowResult] = Field(default_factory=list)
    clean_jsonl: str = ""
    llm_provider: str = "heuristic"
    llm_model: str = "heuristic-v1"
    duration_ms: int = 0
    warnings: list[str] = Field(default_factory=list)


class SanitizationSummary(BaseModel):
    """Compact summary for listing stored pre-RL sanitization reports."""

    sanitization_id: str
    created_at: datetime
    dataset_name: str
    gate_status: GateStatus
    hygiene_score: int
    total_rows: int
    quarantined_rows: int
    total_threats: int

