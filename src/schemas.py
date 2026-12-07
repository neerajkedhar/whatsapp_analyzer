from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field

# Gemini rejects schemas with min/max bounds, maxItems and many enums ("too many states").
# So the schema sent to the LLM stays plain (int / str / list[str]) and these validators
# enforce the rules AFTER the response comes back (clamp, trim, normalise).


def _clamp_score(v):
    return max(0, min(100, round(float(v))))


def _non_negative(v):
    return max(0, round(float(v)))


def _first3(v):
    return v[:3] if isinstance(v, list) else v


def _winner(v):
    t = str(v).strip().lower()
    return "Both" if t == "both" else t


Score = Annotated[int, BeforeValidator(_clamp_score)]  # 0-100
Count = Annotated[int, BeforeValidator(_non_negative)]  # >= 0
Evidence = Annotated[list[str], BeforeValidator(_first3), Field(description="Up to 3 short quotes")]
Winner = Annotated[str, BeforeValidator(_winner)]  # "user1", "user2" or "Both"



# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------
class ScoreEvidence(BaseModel):
    score: Score
    evidence: Evidence


class SummaryScoreEvidence(BaseModel):
    user1: ScoreEvidence
    user2: ScoreEvidence
    summary: str


class Comparison(BaseModel):
    """Relative comparison. user1 + user2 scores should add up to 100."""

    user1: ScoreEvidence
    user2: ScoreEvidence
    winner: Winner = Field(description="user1, user2 or Both")
    summary: str


# ----------------------------------------------------------------------
# Stats (computed in Python from the parser, not by the LLM)
# ----------------------------------------------------------------------
class UserStats(BaseModel):
    message_count: int
    media_count: int = 0
    avg_words_per_message: float


class Stats(BaseModel):
    user1: UserStats
    user2: UserStats


# ----------------------------------------------------------------------
# Overall vibe + relationship status
# ----------------------------------------------------------------------
class UserContribution(ScoreEvidence):
    contribution: str = Field(description="Positive, Neutral or Negative")


class RelationshipStatus(BaseModel):
    status: str = Field(description='Short label, e.g. "Healthy but occasionally stressed"')
    is_redflag: bool
    relationship_score: Score
    user1: UserContribution
    user2: UserContribution
    main_contributors: list[Winner] = Field(description="Who drives the relationship's tone")
    positive_factors: list[str]
    negative_factors: list[str]
    summary: str


# ----------------------------------------------------------------------
# Comparisons (who is more X)
# ----------------------------------------------------------------------
class Comparisons(BaseModel):
    more_affectionate: Comparison
    dry_replier: Comparison = Field(description="Higher score = shorter, colder replies")
    conversation_carrier: Comparison
    more_flirty: Comparison
    more_caring: Comparison
    more_apologetic: Comparison
    more_supportive: Comparison
    more_initiative: Comparison = Field(description="Who starts conversations / makes plans")
    emotional_openness: Comparison
    humor: Comparison


# ----------------------------------------------------------------------
# Affection, emoji, emotions
# ----------------------------------------------------------------------
class AffectionCounts(BaseModel):
    love_you: Count
    miss_you: Count
    like_you: Count
    compliments: Count
    romantic_messages: Count
    caring_messages: Count
    nicknames: Count
    flirting: Count


class AffectionStats(BaseModel):
    user1: AffectionCounts
    user2: AffectionCounts


class UserEmoji(ScoreEvidence):
    total_emojis: Count
    unique_emojis: Count
    most_used: Annotated[list[str], BeforeValidator(_first3)]


class EmojiAnalysis(BaseModel):
    user1: UserEmoji
    user2: UserEmoji
    most_used_overall: str
    summary: str


class EmotionalAnalysis(BaseModel):
    happiness: SummaryScoreEvidence
    anger: SummaryScoreEvidence
    sadness: SummaryScoreEvidence


# ----------------------------------------------------------------------
# Conflict
# ----------------------------------------------------------------------
class UserConflict(BaseModel):
    initiated: Count
    escalated: Count
    deescalated: Count
    resolved: Count
    apologized: Count
    unresolved: Count
    evidence: Evidence


class ConflictAnalysis(BaseModel):
    user1: UserConflict
    user2: UserConflict
    total_conflicts: Count
    summary: str


# ----------------------------------------------------------------------
# Flags, observations, verdict
# ----------------------------------------------------------------------
class Flag(BaseModel):
    title: str
    user1: ScoreEvidence = Field(description="How strongly this flag applies to user1")
    user2: ScoreEvidence = Field(description="How strongly this flag applies to user2")
    contributors: list[Winner]
    summary: str


class KeyObservation(BaseModel):
    title: str
    description: str
    is_redflag: bool
    user1_evidence: Evidence
    user2_evidence: Evidence


class FinalVerdict(BaseModel):
    status: str
    is_redflag: bool
    summary: str
    main_strength: str
    main_challenge: str


# ----------------------------------------------------------------------
# Top level
# ----------------------------------------------------------------------
class Analysis(BaseModel):
    participants: list[str] = Field(description='Always ["user1", "user2"]')

    overall_vibe: SummaryScoreEvidence
    relationship_status: RelationshipStatus
    comparisons: Comparisons

    affection_analysis: SummaryScoreEvidence
    affection_stats: AffectionStats
    emoji_analysis: EmojiAnalysis
    communication_analysis: SummaryScoreEvidence
    emotional_analysis: EmotionalAnalysis
    conflict_analysis: ConflictAnalysis

    green_flags: list[Flag]
    red_flags: list[Flag]
    key_observations: list[KeyObservation]
    final_verdict: FinalVerdict


class UserMapping(BaseModel):
    user1: str
    user2: str


class ChatAnalysis(BaseModel):
    analysis: Analysis
    user_mapping: UserMapping  # keep last so it appears at the bottom


# ----------------------------------------------------------------------
# Fallback: split into 3 smaller schemas (3 LLM calls), then merge.
# Use this if Gemini still says "too many states" (esp. on flash-lite models).
# ----------------------------------------------------------------------
class PartA(BaseModel):
    overall_vibe: SummaryScoreEvidence
    relationship_status: RelationshipStatus
    comparisons: Comparisons


class PartB(BaseModel):
    affection_analysis: SummaryScoreEvidence
    affection_stats: AffectionStats
    emoji_analysis: EmojiAnalysis
    communication_analysis: SummaryScoreEvidence


class PartC(BaseModel):
    emotional_analysis: EmotionalAnalysis
    conflict_analysis: ConflictAnalysis
    green_flags: list[Flag]
    red_flags: list[Flag]
    key_observations: list[KeyObservation]
    final_verdict: FinalVerdict


def merge_parts(a: PartA, b: PartB, c: PartC, user_mapping: UserMapping) -> ChatAnalysis:
    analysis = Analysis(
        participants=["user1", "user2"],
        **a.model_dump(),
        **b.model_dump(),
        **c.model_dump(),
    )
    return ChatAnalysis(analysis=analysis, user_mapping=user_mapping)