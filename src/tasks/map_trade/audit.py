from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable

from src.tasks.map_trade.models import COLLECTABLE_CARDS
from src.tasks.map_trade.progress import UTC_PLUS_8, ledger_path, weekly_cycle_key
from src.utils.json_store import atomic_write_json, read_json_dict_with_corrupt_backup

COLLECTION_VISUAL_AUDIT_SCHEMA_VERSION = 1
DEFAULT_COLLECTION_VISUAL_AUDIT_FILENAME = "map_collection_visual_status.json"
VALID_COLLECTION_CARD_IDS = frozenset(card.card_id for card in COLLECTABLE_CARDS)
EXPECTED_COLLECTION_CARD_IDS = tuple(card.card_id for card in COLLECTABLE_CARDS)
EXCLUDED_COLLECTION_CARD_IDS = ("Q_sp6", "Q_sp20")


class CollectionVisualAuditStore:
    """Keep visual card-status observations separate from collection progress."""

    def __init__(
        self,
        path: Path | str | None = None,
        now_provider: Callable[[], datetime] | None = None,
    ) -> None:
        # Resolve through the same runtime config root as the progress ledger;
        # relative paths would otherwise depend on the process working folder.
        self.path = (
            Path(path)
            if path is not None
            else ledger_path(DEFAULT_COLLECTION_VISUAL_AUDIT_FILENAME)
        )
        self.now_provider = now_provider or (lambda: datetime.now(UTC_PLUS_8))
        self.state: dict | None = None

    def load(self) -> dict:
        """Load the current week's visual card-status audit document.

        @returns Audit dictionary scoped to the active weekly cycle.
        """
        now = self.now_provider()
        week = weekly_cycle_key(now)
        raw = self._read_json()
        if (
            raw.get("schema_version") != COLLECTION_VISUAL_AUDIT_SCHEMA_VERSION
            or raw.get("weekly_key") != week
        ):
            self.state = self._empty_state(week)
            self._save()
            return self.state

        raw_cards = raw.get("cards", {})
        cards = (
            {
                str(card_id): value
                for card_id, value in raw_cards.items()
                if str(card_id) in VALID_COLLECTION_CARD_IDS and isinstance(value, dict)
            }
            if isinstance(raw_cards, dict)
            else {}
        )
        last_scan = raw.get("last_scan", {})
        self.state = {
            "schema_version": COLLECTION_VISUAL_AUDIT_SCHEMA_VERSION,
            "weekly_key": week,
            "expected_card_ids": list(EXPECTED_COLLECTION_CARD_IDS),
            "excluded_card_ids": list(EXCLUDED_COLLECTION_CARD_IDS),
            "cards": cards,
            "last_scan": last_scan if isinstance(last_scan, dict) else {},
        }
        return self.state

    def save_scan(
        self,
        cards: dict[str, dict],
        *,
        missing_card_ids: list[str] | tuple[str, ...] = (),
        conflict_card_ids: list[str] | tuple[str, ...] = (),
        completed: bool,
    ) -> dict:
        """Merge sanitized card observations from one scan and record scan metadata.

        @param cards Mapping of card_id to visual status payload.
        @param missing_card_ids Card IDs not observed during this scan.
        @param conflict_card_ids Card IDs whose signals conflicted.
        @param completed Whether the scan completed across expected cards.
        @returns Updated and persisted audit dictionary.
        """
        state = self.load()
        sanitized = {
            str(card_id): value
            for card_id, value in cards.items()
            if str(card_id) in VALID_COLLECTION_CARD_IDS and isinstance(value, dict)
        }
        state["cards"].update(sanitized)
        state["last_scan"] = {
            "observed_at": self.now_provider().astimezone(UTC_PLUS_8).isoformat(),
            "completed": bool(completed),
            "observed_card_ids": sorted(sanitized),
            "missing_card_ids": sorted(
                {str(value) for value in missing_card_ids} & VALID_COLLECTION_CARD_IDS
            ),
            "conflict_card_ids": sorted(
                {str(value) for value in conflict_card_ids} & VALID_COLLECTION_CARD_IDS
            ),
        }
        self._save()
        return state

    @staticmethod
    def _empty_state(week: str) -> dict:
        return {
            "schema_version": COLLECTION_VISUAL_AUDIT_SCHEMA_VERSION,
            "weekly_key": week,
            "expected_card_ids": list(EXPECTED_COLLECTION_CARD_IDS),
            "excluded_card_ids": list(EXCLUDED_COLLECTION_CARD_IDS),
            "cards": {},
            "last_scan": {},
        }

    def _read_json(self) -> dict:
        return read_json_dict_with_corrupt_backup(self.path)

    def _save(self) -> None:
        if self.state is None:
            return
        atomic_write_json(self.path, self.state, indent=2, sort_keys=True)
