"""Pydantic schemas for REST endpoints."""

import re
from datetime import date, datetime
from uuid import UUID

from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


DISPLAY_NAME_MAX = 80


def _clean_display_name(value: str) -> str:
    """The name as typed, without surrounding spaces: 1 to 80 characters."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Enter your name.")
    if len(cleaned) > DISPLAY_NAME_MAX:
        raise ValueError(f"Keep your name to {DISPLAY_NAME_MAX} characters or fewer.")
    return cleaned


class RegisterRequest(BaseModel):
    # Eligibility is checked at signup, independently of optional profile data.
    age: int = Field(strict=True, ge=13, le=130)
    privacy_accepted: bool = Field(strict=True)
    terms_accepted: bool = Field(strict=True)
    email: str
    password: str = Field(min_length=6)
    display_name: str = Field(min_length=1)
    role: str = Field(default="client", pattern="^(client|trainer)$")

    @field_validator("display_name")
    @classmethod
    def _name_is_trimmed(cls, value: str) -> str:
        return _clean_display_name(value)

    @field_validator("email")
    @classmethod
    def _email_can_receive_mail(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", cleaned):
            raise ValueError("Enter a valid email address.")
        return cleaned


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class UserMeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    display_name: str
    role: str
    avatar_url: str | None = None
    date_of_birth: date | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    body_fat_percent: float | None = None
    target_weight_kg: float | None = None
    target_body_fat_percent: float | None = None
    weekly_workout_target: int | None = None
    timezone: str
    locale: str


# A profile photo is stored as a small inline image (the app sends ~256 px JPEG,
# about 20-40 KB), so no file storage service is needed.
AVATAR_MAX_CHARS = 200_000
_AVATAR_DATA_URL = re.compile(r"^data:image/(jpeg|png|webp);base64,[A-Za-z0-9+/]+={0,2}$")


class UpdateUserMeRequest(BaseModel):
    display_name: str | None = None
    avatar_url: str | None = None
    date_of_birth: str | None = None
    height_cm: float | None = Field(default=None, ge=80, le=260)
    weight_kg: float | None = Field(default=None, ge=20, le=400)
    body_fat_percent: float | None = Field(default=None, ge=0, le=70)
    target_weight_kg: float | None = Field(default=None, ge=20, le=400)
    target_body_fat_percent: float | None = Field(default=None, ge=1, le=70)
    weekly_workout_target: int | None = Field(default=None, ge=1, le=14)
    timezone: str | None = None
    locale: str | None = None

    @field_validator("display_name")
    @classmethod
    def _name_is_trimmed(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _clean_display_name(value)

    @field_validator("timezone")
    @classmethod
    def _timezone_is_known(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Unknown time zone.") from exc
        return value

    @field_validator("avatar_url")
    @classmethod
    def _avatar_is_a_small_image(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if len(value) > AVATAR_MAX_CHARS:
            raise ValueError("The photo is too large. Choose a smaller photo.")
        if value.startswith("https://") or _AVATAR_DATA_URL.match(value):
            return value
        # file://, blob: and content:// paths only exist on one device.
        raise ValueError("The photo must be a JPEG, PNG or WebP image.")


class DeleteUserMeRequest(BaseModel):
    """Re-authentication for permanent account deletion.

    The current password is required so that an unlocked phone (or a stolen
    access token) is not enough to destroy the account irreversibly.
    """

    password: str = Field(min_length=1)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=6, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class ResetPasswordRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    code: str = Field(pattern=r"^\d{6}$")
    new_password: str = Field(min_length=6, max_length=128)


class MessageResponse(BaseModel):
    detail: str


class AdminUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    email: str
    display_name: str = Field(alias="displayName")
    role: str
    subscription_plan: str = Field(alias="subscriptionPlan")
    created_at: datetime = Field(alias="createdAt")


class UpdateRoleRequest(BaseModel):
    role: str = Field(pattern="^(client|trainer|admin)$")


class UpdatePlanRequest(BaseModel):
    plan: str = Field(pattern="^(free|plus|pro)$")


class EntitlementLimits(BaseModel):
    """Plan limits. ``None`` means unlimited."""

    model_config = ConfigDict(populate_by_name=True)

    exercise_ids: list[str] | None = Field(alias="exerciseIds")
    history_days: int | None = Field(alias="historyDays")
    max_clients: int | None = Field(alias="maxClients")
    max_programs: int | None = Field(alias="maxPrograms")


class PlanSummary(BaseModel):
    """What one plan includes, whoever is asking."""

    features: list[str]
    limits: EntitlementLimits


class EntitlementsResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    plan: str
    effective_plan: str = Field(alias="effectivePlan")
    early_access: bool = Field(alias="earlyAccess")
    features: list[str]
    limits: EntitlementLimits
    # Every plan's contents, lowest first, so clients can say which plan a
    # locked feature needs (and label paid features during early access)
    # without hard-coding the rules.
    plans: dict[str, PlanSummary] = Field(default_factory=dict)
    # Exercises outside limits.exerciseIds that a trainer's plan unlocks for
    # this user through an assigned program.
    sponsored_exercise_ids: list[str] = Field(default_factory=list, alias="sponsoredExerciseIds")


class AdminStatsResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    total_users: int = Field(alias="totalUsers")
    clients: int
    trainers: int
    admins: int
    completed_sessions: int = Field(alias="completedSessions")
    sessions_last_7d: int = Field(alias="sessionsLast7d")
    active_coaching_links: int = Field(alias="activeCoachingLinks")
    pending_invites: int = Field(alias="pendingInvites")


class InviteCreateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    email: str | None = Field(
        default=None, description="Optional: restrict the invite to this email."
    )
    expires_in_days: int = Field(7, ge=1, le=30, alias="expiresInDays")


class InviteResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    token: str
    email: str | None = None
    status: str
    expires_at: datetime = Field(alias="expiresAt")
    created_at: datetime = Field(alias="createdAt")
    accepted_at: datetime | None = Field(default=None, alias="acceptedAt")


class InviteAcceptRequest(BaseModel):
    sharing_accepted: bool = Field(strict=True, alias="sharingAccepted")
    # An 8-character code ("K7QF-4MZ2", any case, spaces or dashes allowed)
    # or an older long token typed exactly.
    token: str = Field(min_length=1, max_length=200)


class InviteAcceptResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    trainer_id: UUID = Field(alias="trainerId")
    trainer_name: str = Field(alias="trainerName")
    status: str


class ChatSendRequest(BaseModel):
    body: str = Field(min_length=1, max_length=2000)


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    sender_id: UUID = Field(alias="senderId")
    recipient_id: UUID = Field(alias="recipientId")
    body: str
    created_at: datetime = Field(alias="createdAt")
    read_at: datetime | None = Field(default=None, alias="readAt")


class ConversationResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    partner_id: UUID = Field(alias="partnerId")
    partner_name: str = Field(alias="partnerName")
    partner_role: str = Field(alias="partnerRole")
    last_message: str | None = Field(default=None, alias="lastMessage")
    last_at: datetime | None = Field(default=None, alias="lastAt")
    unread_count: int = Field(default=0, alias="unreadCount")


class LiveClientSessionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    session_id: str = Field(alias="sessionId")
    client_id: UUID = Field(alias="clientId")
    client_name: str = Field(alias="clientName")
    exercise_id: str = Field(alias="exerciseId")
    started_at: datetime = Field(alias="startedAt")


class TrainerClientResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    client_id: UUID = Field(alias="clientId")
    display_name: str = Field(alias="displayName")
    email: str
    status: str
    linked_at: datetime = Field(alias="linkedAt")
    # Activity over the client's completed workouts. On /me/trainers these
    # keep their defaults (a client doesn't see their coach's activity).
    last_workout_at: datetime | None = Field(default=None, alias="lastWorkoutAt")
    workouts_last_7_days: int = Field(default=0, alias="workoutsLast7Days")
    avg_form_score_7d: int | None = Field(default=None, alias="avgFormScore7d")


class ProgramExerciseInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    exercise_id: str = Field(alias="exerciseId")
    target_sets: int = Field(1, ge=1, le=20, alias="targetSets")
    target_reps: int = Field(1, ge=1, le=500, alias="targetReps")
    rest_seconds: int = Field(60, ge=0, le=600, alias="restSeconds")
    external_load_kg: float | None = Field(default=None, ge=0, le=300, alias="externalLoadKg")
    notes: str | None = Field(default=None, max_length=300)


class ProgramDayInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    day_index: int = Field(ge=1, le=28, alias="dayIndex")
    notes: str | None = None
    exercises: list[ProgramExerciseInput] = Field(default_factory=list)


class ProgramCreateRequest(BaseModel):
    """Body for creating or replacing a program. dayIndex 1 = Monday ... 7 = Sunday, 8 = Monday of week 2."""

    name: str = Field(max_length=120)
    description: str | None = None
    weeks: int = Field(1, ge=1, le=4)
    days: list[ProgramDayInput] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Give the program a name.")
        return value


class ProgramExerciseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    exercise_id: str = Field(alias="exerciseId")
    position: int
    target_sets: int = Field(alias="targetSets")
    target_reps: int = Field(alias="targetReps")
    rest_seconds: int = Field(alias="restSeconds")
    external_load_kg: float | None = Field(default=None, alias="externalLoadKg")
    notes: str | None = None


class ProgramDayResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    day_index: int = Field(alias="dayIndex")
    notes: str | None = None
    exercises: list[ProgramExerciseResponse] = Field(default_factory=list)


class ProgramResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    name: str
    description: str | None = None
    weeks: int
    created_at: datetime = Field(alias="createdAt")
    updated_at: datetime | None = Field(default=None, alias="updatedAt")
    days: list[ProgramDayResponse] = Field(default_factory=list)


class AssignProgramRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    client_id: UUID = Field(alias="clientId")
    start_date: str | None = Field(
        default=None,
        alias="startDate",
        description="YYYY-MM-DD; moved back to its Monday. Defaults to the Monday of the client's current week.",
    )


class AssignmentResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: UUID
    program_id: UUID = Field(alias="programId")
    program_name: str = Field(alias="programName")
    client_id: UUID = Field(alias="clientId")
    start_date: date = Field(alias="startDate")
    status: str
    created_at: datetime = Field(alias="createdAt")
    days_elapsed: int | None = Field(default=None, alias="daysElapsed")
    sessions_completed: int = Field(default=0, alias="sessionsCompleted")


class PlanExerciseResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    exercise_id: str = Field(alias="exerciseId")
    exercise_name: str = Field(alias="exerciseName")
    prescribed_sets: int = Field(alias="prescribedSets")
    prescribed_reps: int = Field(alias="prescribedReps")
    adjusted_sets: int = Field(alias="adjustedSets")
    adjusted_reps: int = Field(alias="adjustedReps")
    rest_seconds: int = Field(alias="restSeconds")
    external_load_kg: float | None = Field(default=None, alias="externalLoadKg")
    notes: str | None = None
    readiness_score: int = Field(alias="readinessScore")
    fatigue_level: str = Field(alias="fatigueLevel")
    adjustment_note: str | None = Field(default=None, alias="adjustmentNote")


class TodayPlanResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    has_plan: bool = Field(alias="hasPlan")
    rest_day: bool = Field(default=False, alias="restDay")
    program_name: str | None = Field(default=None, alias="programName")
    trainer_name: str | None = Field(default=None, alias="trainerName")
    assignment_id: UUID | None = Field(default=None, alias="assignmentId")
    day_index: int | None = Field(default=None, alias="dayIndex")
    cycle_length: int | None = Field(default=None, alias="cycleLength")
    start_date: date | None = Field(default=None, alias="startDate")
    day_notes: str | None = Field(default=None, alias="dayNotes")
    message: str | None = None
    exercises: list[PlanExerciseResponse] = Field(default_factory=list)


class BodyMetricCreateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    date: str
    weight_kg: float = Field(..., ge=20, le=400, alias="weightKg")
    body_fat_percent: float = Field(..., ge=0, le=70, alias="bodyFatPercent")


class BodyMetricResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    entry_date: date = Field(alias="date")
    weight_kg: float = Field(alias="weightKg")
    body_fat_percent: float = Field(alias="bodyFatPercent")
    created_at: datetime = Field(alias="createdAt")


class ExerciseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str | None = None
    default_difficulty: str


class CreateSessionRequest(BaseModel):
    exercise_id: str = Field(..., alias="exerciseId")
    target_sets: int = Field(1, ge=1, alias="targetSets")
    target_reps: int = Field(1, ge=1, alias="targetReps")
    difficulty: str = "intermediate"
    external_load_kg: float | None = Field(default=None, ge=0, le=300, alias="externalLoadKg")
    body_weight_kg: float | None = Field(default=None, ge=20, le=400, alias="bodyWeightKg")
    assignment_id: UUID | None = Field(default=None, alias="assignmentId")


class EndSessionRequest(BaseModel):
    total_reps: int | None = Field(default=None, ge=0, alias="totalReps")
    avg_form_score: float | None = Field(default=None, ge=0, le=100, alias="avgFormScore")
    external_load_kg: float | None = Field(default=None, ge=0, le=300, alias="externalLoadKg")
    body_weight_kg: float | None = Field(default=None, ge=20, le=400, alias="bodyWeightKg")


class SessionStatsResponse(BaseModel):
    """Completed-workout counts, so clients can show a real total when the
    plan's history window hides older sessions."""

    model_config = ConfigDict(populate_by_name=True)

    total_completed: int = Field(alias="totalCompleted")
    visible_completed: int = Field(alias="visibleCompleted")
    # Days of history the caller's plan shows; None means all of it.
    history_days: int | None = Field(alias="historyDays")


class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    exercise_id: str = Field(alias="exerciseId")
    difficulty: str
    status: str
    target_sets: int = Field(alias="targetSets")
    target_reps: int = Field(alias="targetReps")
    external_load_kg: float | None = Field(default=None, alias="externalLoadKg")
    body_weight_kg: float | None = Field(default=None, alias="bodyWeightKg")
    total_reps: int = Field(alias="totalReps")
    avg_form_score: float | None = Field(default=None, alias="avgFormScore")
    duration_seconds: int | None = Field(default=None, alias="durationSeconds")
    created_at: datetime = Field(alias="createdAt")
    started_at: datetime | None = Field(default=None, alias="startedAt")
    ended_at: datetime | None = Field(default=None, alias="endedAt")


class FatiguePredictRequest(BaseModel):
    exercise_id: str = Field(..., alias="exerciseId")
    user_context: dict = Field(
        default_factory=dict,
        alias="userContext",
        description="Optional: sleepHours, muscleSoreness (1-5), stress (1-5), externalLoadKg, bodyWeightKg.",
    )
    recent_window_days: int = Field(14, ge=1, le=90, alias="recentWindowDays")


class ExplainabilityFactorResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    key: str
    label: str
    impact: int
    detail: str


class FatiguePredictResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    exercise_id: str = Field(alias="exerciseId")
    readiness_score: int = Field(alias="readinessScore")
    fatigue_level: str = Field(alias="fatigueLevel")
    recommendation: str
    factors: list[str]
    generated_at: datetime = Field(alias="generatedAt")
    prediction_id: UUID | None = Field(default=None, alias="predictionId")
    explainability: list[ExplainabilityFactorResponse] = Field(default_factory=list)
    feature_snapshot: dict = Field(default_factory=dict, alias="featureSnapshot")
    # True when the caller's plan only includes the fatigue level, so the
    # recommendation, factors and explanation above were left empty.
    detail_locked: bool = Field(default=False, alias="detailLocked")


class AnalyticsOverviewResponse(BaseModel):
    total_sessions: int = Field(alias="totalSessions")
    completed_sessions: int = Field(alias="completedSessions")
    avg_form_score: float | None = Field(default=None, alias="avgFormScore")


class FeedbackTopErrorItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    code: str
    label: str
    count: int
    severity: str


class FeedbackActionItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    priority: int
    title: str
    why: str
    how_to_fix: str = Field(alias="howToFix")
    cue: str


class SessionFeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    session_id: UUID = Field(alias="sessionId")
    exercise_id: str = Field(alias="exerciseId")
    overall_rating: int = Field(alias="overallRating")
    summary_text: str = Field(alias="summaryText")
    errors_count: int = Field(alias="errorsCount")
    top_errors: list[FeedbackTopErrorItem] = Field(alias="topErrors")
    error_breakdown: dict[str, dict[str, Any]] = Field(alias="errorBreakdown")
    action_items: list[FeedbackActionItem] = Field(alias="actionItems")
    confidence_overall: float | None = Field(alias="confidenceOverall")
    signals_used: dict[str, Any] = Field(alias="signalsUsed")
    version: str
    generated_at: datetime = Field(alias="generatedAt")
    updated_at: datetime = Field(alias="updatedAt")
    # False when the caller's plan only includes the short review: the lists
    # above then hold the top issue and one action item, not all of them.
    full_review: bool = Field(default=True, alias="fullReview")


class ReportUserResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: UUID
    email: str
    display_name: str = Field(alias="displayName")


class DailyReportSummaryResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    date: date
    timezone: str
    total_sessions: int = Field(alias="totalSessions")
    total_reps: int = Field(alias="totalReps")
    total_duration_seconds: int = Field(alias="totalDurationSeconds")
    avg_form_score: float | None = Field(default=None, alias="avgFormScore")
    total_external_load_volume_kg: float | None = Field(
        default=None,
        alias="totalExternalLoadVolumeKg",
        description="Sum of externalLoadKg * reps for weighted rep-based workouts.",
    )


class ReportRepStatsResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    rep_count: int = Field(alias="repCount")
    avg_range_of_motion: float | None = Field(default=None, alias="avgRangeOfMotion")
    avg_rep_duration_ms: float | None = Field(default=None, alias="avgRepDurationMs")
    avg_form_score: float | None = Field(default=None, alias="avgFormScore")
    depth_quality_counts: dict[str, int] = Field(default_factory=dict, alias="depthQualityCounts")


class DailyReportSessionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    session_id: UUID = Field(alias="sessionId")
    exercise_id: str = Field(alias="exerciseId")
    exercise_name: str = Field(alias="exerciseName")
    difficulty: str
    target_sets: int = Field(alias="targetSets")
    target_reps: int = Field(alias="targetReps")
    total_reps: int = Field(alias="totalReps")
    avg_form_score: float | None = Field(default=None, alias="avgFormScore")
    duration_seconds: int | None = Field(default=None, alias="durationSeconds")
    started_at: datetime | None = Field(default=None, alias="startedAt")
    ended_at: datetime | None = Field(default=None, alias="endedAt")
    external_load_kg: float | None = Field(default=None, alias="externalLoadKg")
    body_weight_kg: float | None = Field(default=None, alias="bodyWeightKg")
    uses_external_load: bool = Field(alias="usesExternalLoad")
    estimated_volume_load_kg: float | None = Field(default=None, alias="estimatedVolumeLoadKg")
    feedback: SessionFeedbackResponse | None = None
    rep_stats: ReportRepStatsResponse = Field(alias="repStats")


class DailyReportResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    generated_at: datetime = Field(alias="generatedAt")
    user: ReportUserResponse
    summary: DailyReportSummaryResponse
    sessions: list[DailyReportSessionResponse]

