"""Pairs left and right knee lifts into reps for running-style exercises."""

from typing import Dict, Optional


class LegPairTracker:
    """
    One rep is one lift of each knee, whichever leg starts.

    Each leg is followed on its own because in a fast run one knee is already
    coming up while the other is still on its way down.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.raised: Dict[str, bool] = {"left": False, "right": False}
        self.first_leg: Optional[str] = None
        self.pair_started_at: Optional[float] = None
        self._raised_at: Dict[str, float] = {"left": 0.0, "right": 0.0}

    def update(self, leg: str, *, is_up: bool, is_down: bool, timestamp: float) -> Optional[str]:
        """
        Feed one leg. Between "up" and "down" the leg keeps its last position.

        Returns:
            "up" when the knee comes up, "down" when it goes back down, "pair"
            when it goes back down and completes a left+right pair, else None.
        """
        if is_up and not self.raised[leg]:
            self.raised[leg] = True
            self._raised_at[leg] = timestamp
            return "up"

        if is_down and self.raised[leg]:
            self.raised[leg] = False
            if self.first_leg in (None, leg):
                # First knee of a pair, or the same knee twice: wait for the other one.
                self.first_leg = leg
                self.pair_started_at = self._raised_at[leg]
                return "down"
            self.first_leg = None
            return "pair"

        return None
