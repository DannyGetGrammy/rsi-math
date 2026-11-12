"""Prototype reward functions for Math RSI."""

VALID_STATUSES = {"correct", "incorrect", "unparseable"}
VALID_VERDICTS = {"correct", "incorrect", "uncertain"}


def correctness(status: str) -> int:
    """Convert checker status into binary correctness."""
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid answer status: {status}")
    return int(status == "correct")


def solver_rewards(
    initial_status: str,
    revised_status: str,
    revision_bonus: float = 0.25,
) -> dict:
    """Return separate rewards for initial and revision actions."""
    c0 = correctness(initial_status)
    c1 = correctness(revised_status)

    return {
        "initial": float(c0),
        "revision": float(
            c1 + revision_bonus * (c1 - c0)
        ),
    }


def judge_reward(
    initial_status: str,
    revised_status: str,
    judge_verdict: str,
    verdict_weight: float = 0.5,
    improvement_weight: float = 0.5,
) -> float:
    """Reward accurate verdicts and useful downstream revisions."""
    c0 = correctness(initial_status)
    c1 = correctness(revised_status)

    if judge_verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid judge verdict: {judge_verdict}")

    predicted_correct = judge_verdict == "correct"
    verdict_accurate = int(
        judge_verdict != "uncertain"
        and predicted_correct == bool(c0)
    )

    improvement = c1 - c0

    return float(
        verdict_weight * verdict_accurate
        + improvement_weight * improvement
    )
