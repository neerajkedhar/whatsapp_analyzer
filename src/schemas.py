"""Pydantic models for strict JSON output."""
from pydantic import BaseModel, Field


class TraitWinner(BaseModel):
    person: str = Field(
        description="Name of the participant who fits this trait most, or 'Tie' if equal."
    )
    score: int = Field(
        ge=1,
        le=100,
        description="Intensity score from 1 to 100 based on the chat.",
    )
    reasoning: str = Field(
        description="Short, specific explanation referencing their texting habits."
    )
    evidence: list[str] = Field(
        max_length=3,
        description="1 to 3 short direct quotes from the chat that prove this.",
    )


class ChatAnalysis(BaseModel):
    participants: list[str] = Field(description="Names of the people in the chat.")
    overall_vibe: str = Field(
        description="A 3-to-5 word label for the dynamic (e.g., 'Playful chaotic energy', 'One-sided dry texting')."
    )
    more_in_love: TraitWinner = Field(
        description="Who shows more affection, initiates plans, double-texts, or expresses care."
    )
    dry_replier: TraitWinner = Field(
        description="Who gives short, low-effort replies like 'ok', 'hmm', 'nice', or leaves threads hanging."
    )
    conversation_carrier: TraitWinner = Field(
        description="Who asks more questions and keeps the conversation alive."
    )
    green_flags: list[str] = Field(
        max_length=3,
        description="Up to 3 positive communication habits observed in the chat.",
    )
    red_flags: list[str] = Field(
        max_length=3,
        description="Up to 3 concerning or frustrating communication habits observed.",
    )
    summary: str = Field(
        description="A fun, grounded 2-to-3 sentence summary of the relationship dynamic."
    )