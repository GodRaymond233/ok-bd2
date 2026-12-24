from __future__ import annotations

import json
import os
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable
from uuid import uuid4

from src.tasks.map_trade.data import SHOP_PURCHASE_REFERENCES
from src.tasks.map_trade.models import (
    ABSORB_ONLY_VERIFIED_CARD_IDS,
    COLLECTABLE_CARDS,
    COLLECTION_ACTION_NAMES,
    DEFAULT_RECIPES,
    REGISTERED_COLLECTION_CARDS,
    CollectionActionState,
    CollectionMapRole,
    collection_action_name,
    collection_action_policy,
)
from src.utils.beijing_time import BEIJING_TZ, COLLECTION_REFRESH_HOUR
from src.utils.json_store import atomic_write_json, read_json_dict_with_corrupt_backup

UTC_PLUS_8 = BEIJING_TZ
# Version 3 introduced role-specific weekly cards.  Version 4 added the
# daily/card/role/action ledger.  Version 5 records cooking per recipe so a
# partial cooking run remains safely resumable. Version 6 separates weekly
# map evidence from actual daily casts and includes cartridge cooldowns.
# Version 7 scopes card verification to the action policy that produced it.
# Version 8 derives skill budgets from trusted HUD counts.
# Version 11 adds the chapter-18 safe area; older readers would discard that role.
# Version 14 adds daily-only escape suppression slots (escape_suppress_1/2).
STATE_SCHEMA_VERSION = 14
SUPPORTED_STATE_SCHEMA_VERSIONS = frozenset({3, 4, 5, 6, 7, 8, 9, 11, 12, 13, STATE_SCHEMA_VERSION})
_development_directory: Path | None = None


def configure_development_ledger(directory: str | None) -> None:
    """Called only by the development entry point; explicit paths bypass it."""
    global _development_directory
    if directory is None:
        _development_directory = None
        return
    path = Path(directory).expanduser()
    if not path.is_absolute():
        raise ValueError("开发账本目录必须是绝对路径")
    path.mkdir(parents=True, exist_ok=True)
    _development_directory = path.resolve()


def ledger_path(filename: str) -> Path:
    if _development_directory is not None:
        return _development_directory / filename
    from ok import Config
    from ok.util.file import get_relative_path

    return Path(get_relative_path(Config.config_folder, filename))


VALID_CARD_IDS = frozenset(card.card_id for card in REGISTERED_COLLECTION_CARDS)
VALID_TARGET_KEYS = {
    card.card_id: frozenset(target.key for target in card.targets)
    for card in REGISTERED_COLLECTION_CARDS
}
VALID_FAVORITE_SHOP_IDS = frozenset(SHOP_PURCHASE_REFERENCES)
FAVORITE_PLAN_VERSION = 2
VALID_ACTION_NAMES = COLLECTION_ACTION_NAMES
ESCAPE_SUPPRESS_ROLES = ("escape_suppress_1", "escape_suppress_2")
VALID_MAP_ROLE_NAMES = (
    frozenset(role.value for role in CollectionMapRole)
    | frozenset(ESCAPE_SUPPRESS_ROLES)
)


def _normalize_action_policy(required_actions: Iterable[str] | None) -> frozenset[str]:
    return frozenset(collection_action_policy(required_actions))


def _action_policy_key(required_actions: Iterable[str] | None) -> str:
    return "|".join(sorted(_normalize_action_policy(required_actions)))


def _effective_time(now: datetime) -> datetime:
    localized = now.astimezone(UTC_PLUS_8)
    return localized - timedelta(hours=COLLECTION_REFRESH_HOUR)


def daily_cycle_key(now: datetime) -> str:
    return _effective_time(now).date().isoformat()


def weekly_cycle_key(now: datetime) -> str:
    effective = _effective_time(now)
    monday = effective.date() - timedelta(days=effective.weekday())
    return monday.isoformat()


@dataclass
class ProgressState:
    weekly_key: str
    daily_key: str
    cards: dict[str, list[str]] = field(default_factory=dict)
    daily_submaps: int = 0
    daily_summons: int = 0
    daily_suppressions: int = 0
    depleted_today: bool = False
    # Required free casts when planning stopped; None retains an unexplained stop.
    depleted_requirements: dict[str, int] | None = field(default_factory=dict)
    verified_cards: list[str] = field(default_factory=list)
    # Non-default collection policies (for example, development runs with
    # suppression disabled) must not share the production verification marker.
    verified_card_policies: dict[str, list[str]] = field(default_factory=dict)
    visual_completions: dict[str, str] = field(default_factory=dict)
    favorite_week: str = ""
    favorite_cards: list[str] = field(default_factory=list)
    cooking_week: str = ""
    cooking_recipes: list[str] = field(default_factory=list)
    # One record per ``daily_key/card/map_role/action``.  Values are kept as
    # JSON-compatible dictionaries deliberately; this lets a user inspect or
    # repair a stuck action without importing application classes.
    action_records: dict[str, dict[str, object]] = field(default_factory=dict)
    archived_action_records: dict[str, dict[str, object]] = field(default_factory=dict)
    # Last trusted absolute HUD snapshot per action name (used, limit).
    observed_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    weekly_actions: dict[str, dict[str, object]] = field(default_factory=dict)
    cooldown_records: dict[str, str] = field(default_factory=dict)
    count_epochs: dict[str, dict] = field(default_factory=dict)
    count_reset_requests: dict[str, dict] = field(default_factory=dict)

    def completed_targets(self, card_id: str) -> set[str]:
        allowed = VALID_TARGET_KEYS.get(card_id, frozenset())
        return {str(value) for value in self.cards.get(card_id, []) if str(value) in allowed}

    @property
    def weekly_submap_count(self) -> int:
        return sum(len(self.completed_targets(card_id)) for card_id in self.cards)

    @property
    def daily_absorbs(self) -> int:
        return self.daily_submaps

    def card_complete(self, card_id: str) -> bool:
        return self.completed_targets(card_id) == VALID_TARGET_KEYS.get(
            card_id,
            frozenset(),
        )

    def card_verified(
        self,
        card_id: str,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        if not self.card_complete(card_id):
            return False
        policy = _normalize_action_policy(required_actions)
        if policy == VALID_ACTION_NAMES:
            return card_id in self.verified_cards
        policy_key = "|".join(sorted(policy))
        return card_id in self.verified_card_policies.get(policy_key, [])

    def card_visually_complete(
        self, card_id: str, required_actions: Iterable[str] | None = None,
    ) -> bool:
        # The default policy follows this card's absorb-only menu contract;
        # a reduced policy must still verify every explicitly enabled action.
        required = _normalize_action_policy(required_actions)
        return (
            card_id in ABSORB_ONLY_VERIFIED_CARD_IDS
            and self.visual_completions.get(card_id) == "吸收"
            and (
                required == VALID_ACTION_NAMES or required == {"吸收"}
            )
        )

    @property
    def weekly_collection_complete(self) -> bool:
        """Whether every currently supported weekly card is complete and verified."""
        return all(self.card_verified(card.card_id) for card in COLLECTABLE_CARDS)

    @property
    def completed_favorite_cards(self) -> set[str]:
        return {shop_id for shop_id in self.favorite_cards if shop_id in VALID_FAVORITE_SHOP_IDS}

    @property
    def completed_cooking_recipes(self) -> set[str]:
        return {recipe for recipe in self.cooking_recipes if recipe in DEFAULT_RECIPES}


class ProgressStore:
    def __init__(
        self,
        path: Path | str | None = None,
        now_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else ledger_path("map_trade_progress.json")
        self.now_provider = now_provider or (lambda: datetime.now(UTC_PLUS_8))
        self.state: ProgressState | None = None
        self._lock_file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.with_suffix(self.path.suffix + ".lock").open("a+b", buffering=0)
        try:
            if stream.seek(0, 2) == 0:
                stream.write(b"0")
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise RuntimeError(f"账本正被另一实例使用：{self.path}") from exc
        self._lock_file = stream
        return self

    def __exit__(self, *_args):
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None

    def load(self) -> ProgressState:
        """Load the progress ledger, applying weekly/daily rollover and schema migrations.

        @returns Loaded and normalized progress state for the active cycle.
        @raises RuntimeError If the ledger schema is newer/unsupported or epoch records are corrupt.
        """
        now = self.now_provider()
        week = weekly_cycle_key(now)
        day = daily_cycle_key(now)
        raw = self._read_json()
        schema_version = self._safe_nonnegative_int(raw.get("schema_version", 0))
        if schema_version > STATE_SCHEMA_VERSION:
            raise RuntimeError(f"账本版本 {schema_version} 高于程序支持版本，请使用兼容的工作树")
        if schema_version >= 3 and schema_version not in SUPPORTED_STATE_SCHEMA_VERSIONS:
            raise RuntimeError(f"账本版本 {schema_version} 尚无兼容迁移，请使用兼容的工作树")
        if raw and schema_version < STATE_SCHEMA_VERSION:
            backup = self.path.with_suffix(f".schema-{schema_version}.backup.json")
            if not backup.exists():
                shutil.copy2(self.path, backup)
        if raw.get("favorite_plan_version") != FAVORITE_PLAN_VERSION:
            raw.pop("favorite_week", None)
            raw.pop("favorite_cards", None)
        cooldown_records = raw.get("cooldown_records", {})
        legacy_cooldown = self.path.parent / "collection_cooldown.json"
        cooldown_records = (
            {str(k): str(v) for k, v in cooldown_records.items() if isinstance(v, str)}
            if isinstance(cooldown_records, dict) else {}
        )
        if schema_version < 6 and legacy_cooldown.exists():
            legacy_records = json.loads(legacy_cooldown.read_text(encoding="utf-8"))
            if isinstance(legacy_records, dict):
                cooldown_records = {
                    **{str(k): v for k, v in legacy_records.items() if isinstance(v, str)},
                    **cooldown_records,
                }

        if raw.get("weekly_key") != week:
            # Weekly rollover must retain unresolved action evidence for
            # auditability instead of discarding it with the old card state.
            archived = self._archive_payload_records(raw)
            self.state = ProgressState(
                weekly_key=week,
                daily_key=day,
                archived_action_records=archived,
                cooldown_records=cooldown_records,
            )
            self.save()
            return self.state

        # Schema 1/2 stored incompatible map identities. Compatible schemas
        # preserve map/trade state; daily consumption is rebuilt from casts.
        if schema_version not in SUPPORTED_STATE_SCHEMA_VERSIONS:
            cooking_week = str(raw.get("cooking_week", ""))
            self.state = ProgressState(
                weekly_key=week,
                daily_key=day,
                favorite_week=str(raw.get("favorite_week", "")),
                favorite_cards=self._sanitize_favorite_cards(raw.get("favorite_cards", [])),
                cooking_week=cooking_week,
                cooking_recipes=self._migrate_cooking_recipes(
                    raw,
                    cooking_week=cooking_week,
                    weekly_key=week,
                ),
                cooldown_records=cooldown_records,
            )
            self.save()
            return self.state

        return self._restore_current_week(raw, week, day, schema_version, cooldown_records)

    def _restore_count_epochs(self, raw: dict) -> None:
        for field_name in ("count_epochs", "count_reset_requests"):
            values = raw.get(field_name, {})
            if not isinstance(values, dict) or any(
                action not in VALID_ACTION_NAMES or not isinstance(value, dict)
                for action, value in values.items()
            ):
                raise RuntimeError("技能计数周期记录损坏，停止消费")
            setattr(self.state, field_name, deepcopy(values))
        for epoch in self.state.count_epochs.values():
            if type(epoch.get("history_offset")) is not int or epoch["history_offset"] < 0:
                raise RuntimeError("技能计数周期基线损坏，停止消费")
        totals = {
            "吸收": self.state.daily_absorbs,
            "召集": self.state.daily_summons,
            "压制": self.state.daily_suppressions,
        }
        if any(
            epoch["history_offset"] > totals[action]
            for action, epoch in self.state.count_epochs.items()
        ):
            raise RuntimeError("技能计数周期超出历史消耗，停止消费")

    def _restore_current_week(
        self, raw: dict, week: str, day: str, schema_version: int, cooldown_records: dict,
    ) -> ProgressState:
        """Restore compatible records before applying daily rollover and schema migrations."""
        quarantine: dict[str, dict[str, object]] = {}
        raw_actions = raw.get("action_records", {})
        excluded_actions = isinstance(raw_actions, dict) and any(
            isinstance(record, dict) and str(record.get("card_id", "")) not in VALID_CARD_IDS
            for record in raw_actions.values()
        )
        cards = self._sanitize_cards(raw.get("cards", {}))
        active_records = self._sanitize_action_records(
            raw.get("action_records", {}),
            str(raw.get("daily_key", day)),
            quarantine,
        )
        archived_records = self._sanitize_action_records(
            raw.get("archived_action_records", {}),
            None,
            quarantine,
        )
        archived_records.update(quarantine)
        cooking_week = str(raw.get("cooking_week", ""))
        raw_visual = raw.get("visual_completions")
        self.state = ProgressState(
            weekly_key=week,
            daily_key=str(raw.get("daily_key", day)),
            cards=cards,
            daily_submaps=self._safe_nonnegative_int(raw.get("daily_submaps", 0)),
            daily_summons=self._safe_nonnegative_int(raw.get("daily_summons", 0)),
            daily_suppressions=self._safe_nonnegative_int(raw.get("daily_suppressions", 0)),
            depleted_today=bool(raw.get("depleted_today", False)),
            verified_cards=self._sanitize_verified_cards(raw.get("verified_cards", []), cards),
            verified_card_policies=self._sanitize_verified_card_policies(
                raw.get("verified_card_policies", {}), cards,
            ),
            visual_completions={
                card_id: "吸收" for card_id in ABSORB_ONLY_VERIFIED_CARD_IDS
                if isinstance(raw_visual, dict) and raw_visual.get(card_id) == "吸收"
            },
            favorite_week=str(raw.get("favorite_week", "")),
            favorite_cards=self._sanitize_favorite_cards(raw.get("favorite_cards", [])),
            cooking_week=cooking_week,
            cooking_recipes=self._migrate_cooking_recipes(
                raw, cooking_week=cooking_week, weekly_key=week,
            ),
            action_records=active_records,
            cooldown_records=cooldown_records,
            archived_action_records=archived_records,
            observed_counts=self._sanitize_observed_counts(raw.get("observed_counts", {})),
        )
        self._restore_count_epochs(raw)
        return self._migrate_loaded_state(raw, schema_version, excluded_actions, day)

    def _migrate_loaded_state(
        self, raw: dict, schema_version: int, excluded_actions: bool, day: str,
    ) -> ProgressState:
        raw_depleted_requirements = raw.get("depleted_requirements")
        if isinstance(raw_depleted_requirements, dict):
            self.state.depleted_requirements = (
                dict(raw_depleted_requirements)
                if all(action in VALID_ACTION_NAMES and type(amount) is int and amount > 0
                       for action, amount in raw_depleted_requirements.items())
                else None
            )
        elif self.state.depleted_today:
            # Older writers only stored the aggregate flag. Trusted exhausted
            # counts explain it; an unexplained stop remains policy-independent.
            self.state.depleted_requirements = (
                {} if "depleted_requirements" not in raw and self._exhausted_actions() else None
            )
        weekly = raw.get("weekly_actions", {})
        if isinstance(weekly, dict):
            for key, record in weekly.items():
                if not isinstance(record, dict):
                    continue
                parts = str(key).split("|")
                if (len(parts) == 3 and parts[0] in VALID_CARD_IDS
                        and parts[1] in VALID_TARGET_KEYS[parts[0]]
                        and parts[2] in VALID_ACTION_NAMES
                        and record.get("source") in {"click", "observed"}):
                    self.state.weekly_actions[str(key)] = dict(record)
        if schema_version < 7:
            for record in self.state.action_records.values():
                if record["state"] == CollectionActionState.PREEXISTING_USED.value:
                    record.update(state="void", status="void", local_done=False,
                                  pending=False, reservation=False, source="observed")
                elif record.get("local_done"):
                    record["source"] = "click"
                    self._remember_weekly_action(record, "click")
        if schema_version < 7 or excluded_actions:
            self._refresh_daily_counters()
        if schema_version < 8 or excluded_actions:
            # Older ledgers could stop at a fixed budget without HUD evidence.
            self.state.depleted_today = False
            self.state.depleted_requirements = {}
        if self.state.daily_key != day:
            self._archive_daily_actions()
            self.state.daily_key = day
            self.state.daily_submaps = 0
            self.state.daily_summons = 0
            self.state.daily_suppressions = 0
            self.state.depleted_today = False
            self.state.depleted_requirements = {}
            self.state.observed_counts = {}
            self.state.count_epochs = {}
            self.state.count_reset_requests = {}
            self.save()
        elif schema_version != STATE_SCHEMA_VERSION or excluded_actions:
            # Persist the current shape immediately after an older compatible load.
            self.save()
        return self.state

    @staticmethod
    def _safe_nonnegative_int(value) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _sanitize_cards(cls, raw_cards) -> dict[str, list[str]]:
        if not isinstance(raw_cards, dict):
            return {}
        cards = {}
        for card, values in raw_cards.items():
            if str(card) not in VALID_CARD_IDS:
                continue
            if not isinstance(values, list):
                continue
            allowed = VALID_TARGET_KEYS[str(card)]
            completed = {str(value) for value in values if str(value) in allowed}
            cards[str(card)] = sorted(completed)
        return cards

    @staticmethod
    def _sanitize_favorite_cards(raw_cards) -> list[str]:
        if not isinstance(raw_cards, list):
            return []
        return sorted({str(value) for value in raw_cards} & VALID_FAVORITE_SHOP_IDS)

    @staticmethod
    def _sanitize_cooking_recipes(raw_recipes) -> list[str]:
        if not isinstance(raw_recipes, list):
            return []
        completed = {str(value) for value in raw_recipes if str(value) in DEFAULT_RECIPES}
        return [recipe for recipe in DEFAULT_RECIPES if recipe in completed]

    @classmethod
    def _migrate_cooking_recipes(
        cls,
        raw: dict,
        *,
        cooking_week: str,
        weekly_key: str,
    ) -> list[str]:
        if "cooking_recipes" in raw:
            return cls._sanitize_cooking_recipes(raw.get("cooking_recipes"))
        # Before schema 5, cooking had only one whole-week marker.  Preserve
        # that meaning by treating all formerly supported recipes as complete.
        if cooking_week == weekly_key:
            return list(DEFAULT_RECIPES)
        return []

    @staticmethod
    def _sanitize_verified_cards(raw_cards, cards: dict[str, list[str]]) -> list[str]:
        if not isinstance(raw_cards, list):
            return []
        # Preserve the user's explicit verification ledger across schema 3→4
        # migration.  ``card_verified`` still requires all role targets, so a
        # stale/incomplete entry cannot authorize a run; it is merely retained
        # instead of silently discarded during migration.
        return sorted({str(value) for value in raw_cards} & VALID_CARD_IDS)

    @staticmethod
    def _sanitize_verified_card_policies(
        raw_policies,
        cards: dict[str, list[str]],
    ) -> dict[str, list[str]]:
        if not isinstance(raw_policies, dict):
            return {}
        policies: dict[str, list[str]] = {}
        for raw_key, raw_cards in raw_policies.items():
            key = str(raw_key)
            parts = key.split("|")
            if (
                not parts
                or any(part not in VALID_ACTION_NAMES for part in parts)
                or "吸收" not in parts
                or key != "|".join(sorted(set(parts)))
                or set(parts) == VALID_ACTION_NAMES
                or not isinstance(raw_cards, list)
            ):
                continue
            policies[key] = sorted(
                {
                    str(card_id)
                    for card_id in raw_cards
                    if str(card_id) in VALID_CARD_IDS
                    and set(cards.get(str(card_id), ()))
                    == set(VALID_TARGET_KEYS.get(str(card_id), ()))
                }
            )
        return policies

    @staticmethod
    def _sanitize_record_baseline(record: dict[str, object], state: str) -> None:
        baseline_present = "baseline" in record
        baseline = record.get("baseline")
        invalid_baseline = False
        if not isinstance(baseline, (list, tuple)) or len(baseline) != 2:
            record.pop("baseline", None)
            invalid_baseline = baseline_present
        else:
            try:
                baseline_used, baseline_limit = int(baseline[0]), int(baseline[1])
            except (TypeError, ValueError):
                record.pop("baseline", None)
                invalid_baseline = True
            else:
                if baseline_used < 0 or baseline_limit <= 0 or baseline_used > baseline_limit:
                    record.pop("baseline", None)
                    invalid_baseline = True
                else:
                    record["baseline"] = [baseline_used, baseline_limit]
        if not invalid_baseline:
            return
        record["invalid_baseline"] = baseline
        if state in {
            CollectionActionState.ARMED.value,
            CollectionActionState.CLICKED.value,
            CollectionActionState.BLOCKED.value,
            CollectionActionState.LOCAL_DONE.value,
            CollectionActionState.PENDING.value,
        }:
            # A damaged count cannot prove that a persisted click did not consume.
            record.update(
                previous_state=state,
                state=CollectionActionState.BLOCKED.value,
                status=CollectionActionState.BLOCKED.value,
                local_done=False,
                pending=False,
                reservation=True,
                covered=False,
                message="动作基线损坏，保留消费预留，需核对账本后恢复",
            )
        elif state == CollectionActionState.ARCHIVED.value:
            record["reservation"] = False

    @classmethod
    def _sanitize_one_action_record(
        cls,
        key: str,
        raw_value,
        daily_key: str | None,
        valid_states: set[str],
    ) -> tuple[dict[str, object] | None, dict[str, object] | None]:
        if not isinstance(raw_value, dict):
            return None, {
                "raw": repr(raw_value)[:320],
                "key": key,
                "state": CollectionActionState.ARCHIVED.value,
                "status": CollectionActionState.ARCHIVED.value,
                "reservation": False,
            }
        record = dict(raw_value)
        record_daily = str(record.get("daily_key", ""))
        card_id = str(record.get("card_id", ""))
        role = str(record.get("map_role", ""))
        action = str(record.get("action", ""))
        canonical = "|".join((record_daily, card_id, role, action))
        state = str(record.get("state", record.get("status", "")))
        is_valid = (
            bool(record_daily)
            and card_id in VALID_CARD_IDS
            and role in VALID_MAP_ROLE_NAMES
            and action in VALID_ACTION_NAMES
            and (role not in ESCAPE_SUPPRESS_ROLES or action == "压制")
            and state in valid_states
            and (
                key == canonical
                or (daily_key is None and key.startswith(canonical + "|attempt:"))
            )
            and (daily_key is None or record_daily == daily_key)
        )
        if not is_valid:
            quarantined = dict(record)
            quarantined["state"] = CollectionActionState.ARCHIVED.value
            quarantined["status"] = CollectionActionState.ARCHIVED.value
            quarantined["reservation"] = False
            return None, quarantined
        record["state"] = state
        record["status"] = state
        record["card_id"] = card_id
        record["map_role"] = role
        record["action"] = action
        record["daily_key"] = record_daily
        record["covered"] = bool(record.get("covered", False))
        record["local_done"] = bool(record.get("local_done", False))
        record["retry_reserve"] = cls._safe_nonnegative_int(record.get("retry_reserve", 0))
        record["reservation"] = bool(
            record.get("reservation", state in {
                CollectionActionState.ARMED.value,
                CollectionActionState.CLICKED.value,
                CollectionActionState.LOCAL_DONE.value,
                CollectionActionState.PENDING.value,
                CollectionActionState.BLOCKED.value,
            })
        )
        cls._sanitize_record_baseline(record, state)
        return record, None

    @classmethod
    def _sanitize_action_records(
        cls,
        raw_records,
        daily_key: str | None,
        quarantine: dict[str, dict[str, object]] | None = None,
    ) -> dict[str, dict[str, object]]:
        if not isinstance(raw_records, dict):
            return {}
        valid_states = {state.value for state in CollectionActionState}
        records: dict[str, dict[str, object]] = {}
        for raw_key, raw_value in raw_records.items():
            key = str(raw_key)
            record, quarantined = cls._sanitize_one_action_record(
                key, raw_value, daily_key, valid_states,
            )
            if quarantined is not None:
                if quarantine is not None:
                    quarantine_key = key if key.startswith("quarantine|") else f"quarantine|{key}"
                    quarantine[quarantine_key] = quarantined
                continue
            if record is not None:
                records[key] = record
        return records

    @classmethod
    def _archive_payload_records(cls, raw: dict) -> dict[str, dict[str, object]]:
        quarantine: dict[str, dict[str, object]] = {}
        archived = cls._sanitize_action_records(
            raw.get("action_records", {}),
            None,
            quarantine,
        )
        archived.update(
            cls._sanitize_action_records(
                raw.get("archived_action_records", {}),
                None,
                quarantine,
            )
        )
        archived.update(quarantine)
        for key, record in archived.items():
            record["state"] = CollectionActionState.ARCHIVED.value
            record["status"] = CollectionActionState.ARCHIVED.value
            record["reservation"] = False
            archived[key] = record
        return archived

    @classmethod
    def _sanitize_observed_counts(cls, raw_counts) -> dict[str, tuple[int, int]]:
        if not isinstance(raw_counts, dict):
            return {}
        counts: dict[str, tuple[int, int]] = {}
        for action, raw_value in raw_counts.items():
            action_name = str(action)
            if action_name not in VALID_ACTION_NAMES:
                continue
            if not isinstance(raw_value, (list, tuple)) or len(raw_value) != 2:
                continue
            try:
                used, observed_limit = int(raw_value[0]), int(raw_value[1])
            except (TypeError, ValueError):
                continue
            if used < 0 or observed_limit <= 0 or used > observed_limit:
                continue
            counts[action_name] = (used, observed_limit)
        return counts

    def _archive_daily_actions(self) -> None:
        """Move unresolved records out of the active day at 08:00 Beijing."""

        state = self._require_state()
        for key, record in state.action_records.items():
            archived = dict(record)
            archived["previous_state"] = record["state"]
            archived["state"] = CollectionActionState.ARCHIVED.value
            archived["status"] = CollectionActionState.ARCHIVED.value
            archived["reservation"] = False
            state.archived_action_records[str(key)] = archived
        state.action_records = {}

    def _read_json(self) -> dict:
        return read_json_dict_with_corrupt_backup(
            self.path,
            non_dict_is_corrupt=True,
            corrupt_error_message=(
                f"账本无法读取，已尝试备份；不会新建空进度覆盖：{self.path}"
            ),
        )

    def save(self) -> None:
        """Atomically persist the current in-memory ledger state to disk.

        @returns None. Does nothing when no state has been loaded yet.
        @raises OSError If atomic persistence fails.
        """
        if self.state is None:
            return
        if self.state.depleted_requirements is not None:
            self.state.depleted_requirements = {
                action: amount for action, amount in self.state.depleted_requirements.items()
                if not self.can_reserve_action(action, amount)
            }
        self.state.depleted_today = self.collection_budget_exhausted()
        payload = {
            "schema_version": STATE_SCHEMA_VERSION,
            "weekly_key": self.state.weekly_key,
            "daily_key": self.state.daily_key,
            "cards": self.state.cards,
            "visual_completions": self.state.visual_completions,
            "daily_submaps": self.state.daily_submaps,
            "daily_summons": self.state.daily_summons,
            "daily_suppressions": self.state.daily_suppressions,
            "depleted_today": self.state.depleted_today,
            "depleted_requirements": self.state.depleted_requirements,
            "verified_cards": sorted(
                set(self.state.verified_cards) & VALID_CARD_IDS
            ),
            "verified_card_policies": {
                key: sorted(set(cards) & VALID_CARD_IDS)
                for key, cards in self.state.verified_card_policies.items()
                if key
                and set(key.split("|")) < VALID_ACTION_NAMES
                and "吸收" in set(key.split("|"))
            },
            "favorite_plan_version": FAVORITE_PLAN_VERSION,
            "favorite_week": self.state.favorite_week,
            "favorite_cards": sorted(self.state.completed_favorite_cards),
            "cooking_week": self.state.cooking_week,
            "cooking_recipes": [
                recipe
                for recipe in DEFAULT_RECIPES
                if recipe in self.state.completed_cooking_recipes
            ],
            "action_records": self.state.action_records,
            "weekly_actions": self.state.weekly_actions,
            "cooldown_records": self.state.cooldown_records,
            "archived_action_records": self.state.archived_action_records,
            "observed_counts": {
                action: list(value)
                for action, value in self.state.observed_counts.items()
            },
            "count_epochs": self.state.count_epochs,
            "count_reset_requests": self.state.count_reset_requests,
        }
        atomic_write_json(self.path, payload, indent=2, sort_keys=True)

    def _remember_weekly_action(self, record: dict, source: str) -> None:
        if str(record.get("map_role", "")) in ESCAPE_SUPPRESS_ROLES:
            return
        key = "|".join(str(record[name]) for name in ("card_id", "map_role", "action"))
        self.state.weekly_actions[key] = {"source": source, "daily_key": record["daily_key"]}

    def weekly_action_complete(self, card_id: str, map_role, action: str) -> bool:
        key = "|".join((card_id, self._role_name(map_role), action))
        record = self._require_state().weekly_actions.get(key)
        return record is not None and not record.get("needs_review", False)

    def _refresh_daily_counters(self) -> None:
        state = self._require_state()
        counts = {action: sum(
            record.get("action") == action and bool(record.get("local_done"))
            and record.get("source", "click") == "click"
            and record.get("state") not in {"void", "archived", "preexisting_used"}
            for record in state.action_records.values()
        ) for action in VALID_ACTION_NAMES}
        state.daily_submaps = counts["吸收"]
        state.daily_summons = counts["召集"]
        state.daily_suppressions = counts["压制"]

    @staticmethod
    def _action_name(action: str) -> str:
        return collection_action_name(action)

    @staticmethod
    def _role_name(map_role: CollectionMapRole | str) -> str:
        value = getattr(map_role, "value", map_role)
        return str(value)

    def action_limit(self, action: str) -> int | None:
        """Return the last trusted HUD limit, or None until one is observed."""
        observed = self._require_state().observed_counts.get(self._action_name(action))
        return observed[1] if observed is not None else None

    def _daily_lower_bound(self, action: str) -> int:
        state = self._require_state()
        action = self._action_name(action)
        total = {
            "吸收": state.daily_absorbs,
            "召集": state.daily_summons,
            "压制": state.daily_suppressions,
        }.get(action, 0)
        return max(0, total - state.count_epochs.get(action, {}).get("history_offset", 0))

    def request_count_reset(self, action: str, observed: tuple[int, int]) -> str:
        state = self._require_state()
        if self._sanitize_observed_counts({action: observed}).get(action) != observed:
            return ""
        previous = self.trusted_action_baseline(action)
        if previous is None or observed[0] >= previous[0] or observed[1] < previous[1]:
            return ""
        request = state.count_reset_requests.get(action, {})
        if request.get("before") != list(previous) or request.get("after") != list(observed):
            request = {
                "before": list(previous), "after": list(observed),
                "token": f"{state.daily_key}/{action}/{uuid4().hex[:12]}",
            }
            state.count_reset_requests[action] = request
            self.save()
        return str(request["token"])

    def confirm_count_reset(self, action: str, observed: tuple[int, int], token: str) -> bool:
        state = self._require_state()
        request = state.count_reset_requests.get(action, {})
        if (
            not token or request.get("token") != token
            or self._sanitize_observed_counts({action: observed}).get(action) != observed
            or request.get("after") != list(observed)
            or request.get("before") != list(self.trusted_action_baseline(action) or ())
        ):
            return False
        previous_state = deepcopy(state)
        try:
            for key, record in list(state.action_records.items()):
                if record.get("action") == action:
                    self._archive_attempt(key, record, "用户确认技能升级或重置，旧周期结果保留")
                    del state.action_records[key]
            total = {"吸收": state.daily_absorbs, "召集": state.daily_summons,
                     "压制": state.daily_suppressions}[action]
            state.count_epochs[action] = {
                **request, "history_offset": total, "confirmed_at": self.now_provider().isoformat(),
            }
            state.observed_counts[action] = observed
            del state.count_reset_requests[action]
            self.save()
        except Exception:
            self.state = previous_state
            raise
        return True

    def _archive_attempt(self, key: str, record: dict, reason: str) -> None:
        self.state.archived_action_records[f"{key}|attempt:{uuid4().hex}"] = {
            **deepcopy(record), "previous_state": record["state"],
            "state": "archived", "status": "archived", "reservation": False,
            "archive_reason": reason,
        }

    def review_card_actions(self, card_id: str, actions: Iterable[str], *, roles=None) -> set[str]:
        state = self._require_state()
        actions = set(actions)
        if card_id not in VALID_CARD_IDS or not actions <= VALID_ACTION_NAMES:
            raise ValueError("invalid collection review")
        reopened = set()
        for role in VALID_TARGET_KEYS[card_id]:
            if roles is not None and role not in roles:
                continue
            for action in actions:
                weekly = state.weekly_actions.get(f"{card_id}|{role}|{action}")
                record = self.get_action_record(card_id, role, action)
                if weekly is not None:
                    weekly["needs_review"] = True
                    reopened.add(role)
                if record is not None and record.get("local_done"):
                    record["needs_review"] = True
                    reopened.add(role)
        state.cards[card_id] = sorted(state.completed_targets(card_id) - reopened)
        state.verified_cards = [value for value in state.verified_cards if value != card_id]
        for cards in state.verified_card_policies.values():
            if card_id in cards:
                cards.remove(card_id)
        state.visual_completions.pop(card_id, None)
        self.save()
        return reopened

    def action_needs_review(self, card_id: str, map_role, action: str) -> bool:
        key = f"{card_id}|{self._role_name(map_role)}|{action}"
        weekly = self.state.weekly_actions.get(key, {})
        record = self.get_action_record(card_id, map_role, action) or {}
        return bool(weekly.get("needs_review") or record.get("needs_review"))

    def prepare_supplement(self, card_id: str, map_role, action: str) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if record is not None and (
            record.get("reservation") or record.get("pending")
            or record.get("state") in {"armed", "clicked", "blocked"}
        ):
            return False
        previous_state = deepcopy(self.state)
        try:
            key = self.action_key(card_id, map_role, action)
            if record is not None:
                self._archive_attempt(key, record, "现场复核需要补采，保留原施放结果")
                del self.state.action_records[key]
            self.state.weekly_actions.pop(f"{card_id}|{self._role_name(map_role)}|{action}", None)
            self.save()
        except Exception:
            self.state = previous_state
            raise
        return True

    def trusted_action_baseline(self, action: str) -> tuple[int, int] | None:
        """Return the trusted count immediately before a local action."""

        action_name = self._action_name(action)
        limit = self.action_limit(action_name)
        if limit is None:
            return None
        state = self._require_state()
        observed = state.observed_counts.get(action_name)
        try:
            if (
                observed is not None
                and len(observed) == 2
                and int(observed[1]) == limit
                and 0 <= int(observed[0]) <= limit
            ):
                return (int(observed[0]), limit)
        except (TypeError, ValueError):
            pass
        return None

    def action_key(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
    ) -> str:
        state = self._require_state()
        return "|".join(
            (
                state.daily_key,
                str(card_id),
                self._role_name(map_role),
                self._action_name(action),
            )
        )

    def get_action_record(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
    ) -> dict[str, object] | None:
        return self._require_state().action_records.get(
            self.action_key(card_id, map_role, action)
        )

    def _effective_used(self, action: str) -> int:
        state = self._require_state()
        action_name = self._action_name(action)
        lower_bound = self._daily_lower_bound(action_name)
        observed = state.observed_counts.get(action_name, (0, 0))[0]
        reservations = 0
        for record in state.action_records.values():
            if (
                str(record.get("action", "")) != action_name
                or not bool(record.get("reservation", False))
                or str(record.get("state", ""))
                in {
                    CollectionActionState.SETTLED.value,
                    CollectionActionState.VOID.value,
                    CollectionActionState.ARCHIVED.value,
                }
            ):
                continue
            baseline = record.get("baseline")
            if "baseline" in record and (
                not isinstance(baseline, (list, tuple)) or len(baseline) < 1
            ):
                continue
            if "baseline" not in record:
                baseline_used = observed
            else:
                try:
                    baseline_used = int(baseline[0])
                except (TypeError, ValueError, IndexError):
                    continue
            if baseline_used >= observed or record.get("state") in {"armed", "clicked", "blocked"}:
                reservations += 1
            reservations += self._safe_nonnegative_int(record.get("retry_reserve", 0))
        return max(lower_bound, observed + reservations)

    def effective_daily_counts(self) -> dict[str, int]:
        return {
            "吸收": self._effective_used("吸收"),
            "召集": self._effective_used("召集"),
            "压制": self._effective_used("压制"),
        }

    def effective_used(self, action: str) -> int:
        """Public read-only view of the safe effective daily count."""

        return self._effective_used(action)

    def _exhausted_actions(self) -> set[str]:
        state = self._require_state()
        return {
            action
            for action, count in state.observed_counts.items()
            if self._effective_used(action) >= count[1]
        }

    def collection_budget_exhausted(
        self, required_actions: Iterable[str] | None = None,
    ) -> bool:
        state = self._require_state()
        if state.depleted_today and state.depleted_requirements is None:
            return True
        required = _normalize_action_policy(required_actions)
        return any(
            not self.can_reserve_action(action, (state.depleted_requirements or {}).get(action, 1))
            for action in required
        )

    def has_unresolved_action(self, card_id: str, map_role, action: str) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        return record is not None and record.get("state") in {
            CollectionActionState.ARMED.value,
            CollectionActionState.CLICKED.value,
            CollectionActionState.BLOCKED.value,
        }

    def has_unresolved_action_for(self, action: str) -> bool:
        """Whether any card or role currently holds an ARMED/CLICKED/BLOCKED record."""
        action_name = self._action_name(action)
        state = self._require_state()
        return any(
            str(record.get("action", "")) == action_name
            and str(record.get("state", "")) in {
                CollectionActionState.ARMED.value,
                CollectionActionState.CLICKED.value,
                CollectionActionState.BLOCKED.value,
            }
            for record in state.action_records.values()
        )

    def next_escape_suppress_role(self, card_id: str) -> str | None:
        """Return the next available daily escape-suppression slot for ``card_id``."""
        if card_id not in VALID_CARD_IDS:
            return None
        for role in ESCAPE_SUPPRESS_ROLES:
            record = self.get_action_record(card_id, role, "压制")
            if record is None or str(record.get("state", "")) == CollectionActionState.VOID.value:
                return role
        return None

    def collection_recovery_targets(
        self, card_id: str, required_actions: Iterable[str] | None = None,
    ) -> set[str]:
        """Find durable work that can be reconciled without another cast."""
        state = self._require_state()
        if state.card_verified(card_id, required_actions):
            return set()
        completed = state.completed_targets(card_id)
        required = _normalize_action_policy(required_actions)
        all_actions_ready = self.card_actions_complete(card_id, required)
        return {
            target_key
            for target_key in VALID_TARGET_KEYS.get(card_id, ())
            if all_actions_ready
            or (
                target_key not in completed
                and self._target_actions_ready(card_id, target_key, required_actions=required)
            )
            or any(
                self.has_unresolved_action(card_id, target_key, action)
                for action in (
                    ("吸收",) if target_key == CollectionMapRole.MAIN_AREA.value else required
                )
            )
        }

    def pending_action_records(self) -> tuple[dict[str, object], ...]:
        state = self._require_state()
        return tuple(
            dict(record)
            for record in state.action_records.values()
            if str(record.get("state", ""))
            in {
                CollectionActionState.PREEXISTING_USED.value,
                CollectionActionState.PENDING.value,
                CollectionActionState.LOCAL_DONE.value,
            }
            and bool(record.get("local_done", False))
            and bool(record.get("pending", False))
        )

    def can_reserve_action(self, action: str, amount: int = 1) -> bool:
        """Check whether the daily budget can safely reserve ``amount`` more casts.

        @param action Collection action name or alias.
        @param amount Number of casts to reserve.
        @returns True when the action limit is unknown or has enough remaining headroom.
        """
        action_name = self._action_name(action)
        if action_name not in VALID_ACTION_NAMES:
            return False
        limit = self.action_limit(action_name)
        return limit is None or self._effective_used(action) + max(0, int(amount)) <= limit

    def collection_plan_requirements(
        self,
        remaining_targets: list[object] | tuple[object, ...],
        *,
        card_id: str | None = None,
        required_actions: Iterable[str] | None = None,
    ) -> dict[str, int]:
        needed = dict.fromkeys(VALID_ACTION_NAMES, 0)
        enabled = _normalize_action_policy(required_actions)
        for target in remaining_targets:
            actions = (
                ("吸收",) if target.role is CollectionMapRole.MAIN_AREA else VALID_ACTION_NAMES
            )
            for action in actions:
                if action not in enabled:
                    continue
                if card_id is not None and (
                    self.weekly_action_complete(card_id, target.role, action)
                    or self.has_unresolved_action(card_id, target.role, action)
                ):
                    continue
                needed[action] += 1
        return needed

    def can_plan_collection(
        self,
        remaining_targets: list[object] | tuple[object, ...],
        *,
        card_id: str | None = None,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        """Check enabled actions against trusted counts and uncovered reserves."""
        needed = self.collection_plan_requirements(
            remaining_targets, card_id=card_id, required_actions=required_actions,
        )
        state = self._require_state()
        if state.depleted_today and state.depleted_requirements is None:
            return not any(needed.values())
        return all(
            self.can_reserve_action(action, count)
            for action, count in needed.items()
            if count
        )

    def arm_action(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
        *,
        baseline: tuple[int, int] | None = None,
    ) -> bool:
        """Persist ARMED before a recognized-center click.

        Args:
            card_id: A supported collection cartridge identifier.
            map_role: The target map's durable role or key.
            action: The enabled collection action to reserve.
            baseline: Trusted pre-click (used, limit) count, when available.

        Returns:
            True once the reservation is saved; False if an existing record
            or the daily budget prevents another click. Only an explicitly
            VOID record may be re-armed; unresolved consumption stays blocked.

        Raises:
            ValueError: The cartridge identifier is unsupported.
            OSError: Persistence fails; the caller must not issue the click.
        """

        state = self._require_state()
        if card_id not in VALID_CARD_IDS:
            raise ValueError(f"invalid collection card: {card_id}")
        role = self._role_name(map_role)
        action_name = self._action_name(action)
        if role not in VALID_MAP_ROLE_NAMES:
            raise ValueError(f"invalid collection map role: {role}")
        if role in ESCAPE_SUPPRESS_ROLES and action_name != "压制":
            raise ValueError(f"escape suppress role only accepts 压制: {role}/{action_name}")
        key = self.action_key(card_id, role, action_name)
        existing = state.action_records.get(key)
        if existing is not None:
            if str(existing.get("state", "")) == CollectionActionState.VOID.value:
                if not self.can_reserve_action(action_name):
                    self.mark_depleted_today({action_name: 1})
                    return False
                self._archive_attempt(key, existing, "重新准备已明确失败的动作")
                existing["state"] = CollectionActionState.ARMED.value
                existing["status"] = CollectionActionState.ARMED.value
                existing["local_done"] = False
                existing["pending"] = False
                existing["covered"] = False
                existing["reservation"] = True
                if baseline is not None:
                    existing["baseline"] = list(baseline)
                existing["attempts"] = self._safe_nonnegative_int(
                    existing.get("attempts", 0)
                ) + 1
                existing["armed_at"] = self.now_provider().isoformat()
                self.save()
                return True
            return False
        if not self.can_reserve_action(action_name):
            self.mark_depleted_today({action_name: 1})
            return False
        record = {
            "daily_key": state.daily_key,
            "card_id": str(card_id),
            "map_role": role,
            "action": action_name,
            "state": CollectionActionState.ARMED.value,
            "status": CollectionActionState.ARMED.value,
            "local_done": False,
            "pending": False,
            "covered": False,
            "reservation": True,
            "attempts": 1,
            "armed_at": self.now_provider().isoformat(),
            "count_epoch": state.count_epochs.get(action_name, {}).get("token", ""),
        }
        if baseline is not None:
            record["baseline"] = list(baseline)
        state.action_records[key] = record
        self.save()
        return True

    def mark_action_clicked(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
    ) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if record is None:
            return False
        state = str(record.get("state", ""))
        if state in {
            CollectionActionState.ARMED.value,
            CollectionActionState.CLICKED.value,
        }:
            record["state"] = CollectionActionState.CLICKED.value
            record["status"] = CollectionActionState.CLICKED.value
            record["reservation"] = True
            record["clicked_at"] = self.now_provider().isoformat()
            self.save()
            return True
        return False

    def has_only_reservation(self, card_id, map_role, action) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        return bool(record and record.get("reservation") and not any(
            other is not record and other.get("action") == action and other.get("reservation")
            for other in self.state.action_records.values()
        ))

    def can_retry_action(self, card_id, map_role, action, baseline) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if (
            action not in {"吸收", "压制"} or record is None
            or record.get("state") not in {"armed", "clicked", "blocked"}
            or record.get("retry_used") or record.get("attempts") != 1
            or record.get("baseline") != list(baseline)
            or record.get("count_epoch", "")
            != self.state.count_epochs.get(action, {}).get("token", "")
            or self.trusted_action_baseline(action) != baseline
            or not self.can_reserve_action(action)
        ):
            return False
        return action == "吸收" or (
            record["state"] in {"clicked", "blocked"} and bool(record.get("clicked_at"))
            and self.has_only_reservation(card_id, map_role, action)
        )

    def arm_action_retry(self, card_id, map_role, action, baseline) -> bool:
        if not self.can_retry_action(card_id, map_role, action, baseline):
            return False
        record = self.get_action_record(card_id, map_role, action)
        previous = deepcopy(self.state)
        try:
            self._archive_attempt(self.action_key(card_id, map_role, action), record,
                                  "同图稳定复核后补点，原投递仍保留一次消耗预留")
            record.update(state="armed", status="armed", reservation=True,
                          retry_reserve=1, retry_used=True, attempts=2,
                          armed_at=self.now_provider().isoformat())
            self.save()
        except Exception:
            self.state = previous
            raise
        return True

    def recover_action_increment(self, card_id, map_role, action, observed) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if record is None or observed is None:
            return False
        baseline = record.get("baseline")
        if (
            record.get("state") not in {"armed", "clicked", "blocked"}
            or record.get("retry_used") or baseline is None
            or tuple(baseline) != self.trusted_action_baseline(action)
            or observed != (baseline[0] + 1, baseline[1])
            or not self.has_only_reservation(card_id, map_role, action)
        ):
            return False
        self.mark_action_local_done(card_id, map_role, action, pending=False, observed=observed)
        self.reconcile_pending(action, observed)
        return True

    def mark_action_unsent(self, card_id, map_role, action) -> None:
        record = self.get_action_record(card_id, map_role, action)
        if record is not None and record.get("retry_reserve"):
            record.update(state="blocked", status="blocked", retry_reserve=0,
                          retry_used=False, attempts=1, reservation=True,
                          message="补点准入取消；仅原投递结果待核验")
            self.save()
        else:
            if record is not None:
                record["attempts"] = max(0, self._safe_nonnegative_int(record.get("attempts")) - 1)
            self.mark_action_void(card_id, map_role, action, "消费回调未执行")

    def mark_action_preexisting_used(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
    ) -> bool:
        state = self._require_state()
        role = self._role_name(map_role)
        if (card_id not in VALID_CARD_IDS or role not in VALID_TARGET_KEYS[card_id]
                or action not in VALID_ACTION_NAMES):
            raise ValueError("invalid preexisting action")
        existing = self.get_action_record(card_id, role, action)
        if existing is not None and existing.get("state") in {"armed", "clicked", "blocked"}:
            return False
        if existing is not None and existing.get("local_done"):
            existing.pop("needs_review", None)
            self._remember_weekly_action(existing, str(existing.get("source", "click")))
            self.save()
            return True
        record = dict(
            daily_key=state.daily_key, card_id=card_id, map_role=role, action=action,
            state="preexisting_used", status="preexisting_used", source="observed",
            local_done=True, pending=False, reservation=False, covered=False, attempts=0,
        )
        state.action_records[self.action_key(card_id, role, action)] = record
        self._remember_weekly_action(record, "observed")
        self.save()
        return True

    def mark_action_local_done(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
        *,
        pending: bool = True,
        observed: tuple[int, int] | None = None,
    ) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if record is None:
            return False
        state = str(record.get("state", ""))
        if state in {
            CollectionActionState.SETTLED.value,
            CollectionActionState.VOID.value,
            CollectionActionState.ARCHIVED.value,
        }:
            return False
        pending = pending or bool(record.get("retry_reserve"))
        next_state = (
            CollectionActionState.PENDING.value
            if pending
            else (
                CollectionActionState.SETTLED.value
                if observed is not None
                else CollectionActionState.LOCAL_DONE.value
            )
        )
        first_completion = not bool(record.get("local_done", False))
        record["state"] = next_state
        record["status"] = next_state
        record["local_done"] = True
        record["pending"] = bool(pending)
        record["reservation"] = bool(pending)
        record["source"] = "click"
        if observed is not None:
            record["observed"] = list(observed)
        self._remember_weekly_action(record, "click")
        if first_completion:
            field_name = {
                "吸收": "daily_submaps", "召集": "daily_summons", "压制": "daily_suppressions",
            }[action]
            setattr(self.state, field_name, getattr(self.state, field_name) + 1)
        self.save()
        return True

    def mark_action_blocked(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
        message: str = "",
    ) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if record is None:
            return False
        record["state"] = CollectionActionState.BLOCKED.value
        record["status"] = CollectionActionState.BLOCKED.value
        record["local_done"] = False
        record["pending"] = False
        record["reservation"] = True
        if message:
            record["message"] = str(message)[:320]
        self.save()
        return True

    def mark_action_void(
        self,
        card_id: str,
        map_role: CollectionMapRole | str,
        action: str,
        message: str = "",
    ) -> bool:
        record = self.get_action_record(card_id, map_role, action)
        if record is None:
            return False
        if record.get("retry_reserve"):
            record["retry_reserve"] = 0
            return self.mark_action_blocked(
                card_id, map_role, action, f"本次失败，原投递仍待核验：{message}",
            )
        record["state"] = CollectionActionState.VOID.value
        record["status"] = CollectionActionState.VOID.value
        record["local_done"] = False
        record["pending"] = False
        record["reservation"] = False
        if message:
            record["message"] = str(message)[:320]
        self.save()
        return True

    def _eligible_pending_records(
        self, action_name: str,
    ) -> list[tuple[str, dict[str, object]]]:
        state = self._require_state()
        return sorted(
            (
                (key, record)
                for key, record in state.action_records.items()
                if str(record.get("action", "")) == action_name
                and not record.get("retry_reserve")
                and str(record.get("state", "")) in {
                    CollectionActionState.PENDING.value,
                    CollectionActionState.LOCAL_DONE.value,
                    CollectionActionState.PREEXISTING_USED.value,
                }
                and bool(record.get("local_done", False))
                and bool(record.get("pending", False))
            ),
            key=lambda item: item[0],
        )

    @staticmethod
    def _record_baseline_used(record: dict[str, object]) -> int | None:
        baseline = record.get("baseline")
        if not (isinstance(baseline, (list, tuple)) and baseline):
            return None
        try:
            return int(baseline[0])
        except (TypeError, ValueError):
            return None

    def _settle_pending_by_delta(
        self,
        pending_records: list[tuple[str, dict[str, object]]],
        observed: tuple[int, int],
        *,
        lower_bound: int,
        positive_delta: int,
    ) -> int:
        used = observed[0]
        settled = 0
        for _key, record in pending_records:
            if positive_delta <= 0:
                break
            if record.get("state") == CollectionActionState.SETTLED.value:
                continue
            baseline = record.get("baseline")
            if isinstance(baseline, (list, tuple)) and baseline:
                baseline_used = self._record_baseline_used(record)
                if baseline_used is None or used <= baseline_used:
                    continue
            elif used <= lower_bound:
                continue
            self._settle_action_record(record, observed)
            settled += 1
            positive_delta -= 1
        return settled

    def reconcile_pending(
        self, action: str, observed: tuple[int, int] | None, *, confirmed_limit: bool = False,
    ) -> int:
        """Settle pending records from a trusted later absolute snapshot.

        Invalid, bare and stale/lower snapshots are ignored. A changed HUD
        limit is accepted only when no unresolved cast depends on the old one.
        Independently confirmed capacity can also settle completed reservations
        when its exact positive delta accounts for every outstanding unit.
        Equal snapshots are accepted only when they are at least the local
        lower bound, making repeated reconciliation idempotent.

        A pending record whose baseline sits below the previously trusted
        snapshot is settled from coverage when that snapshot never saw the
        record eligible: the snapshot may have been persisted from a stable
        read taken right after the click while the record was still
        ARMED/CLICKED (verdict failure, user stop or crash), and from then
        on no snapshot can ever produce a fresh positive delta for it.
        Records the snapshot already offered a delta chance stay on the
        delta path, keeping one consumed unit per settlement.

        @param action The collection action whose pending records are reconciled.
        @param observed A trusted absolute (used, limit) count, or None if unknown.
        @param confirmed_limit Stable ordinary and bordered OCR agree on capacity.
        @returns Number of records settled (0 also covers rejected evidence).
        @raises OSError Saving the updated count or settlement records fails.
        """

        state = self._require_state()
        action_name = self._action_name(action)
        lower_bound = max(0, self._daily_lower_bound(action_name) - self.pending_count(action_name))
        accepted = self._admit_count_snapshot(
            action_name, observed, lower_bound, confirmed_limit=confirmed_limit,
        )
        if accepted is None:
            return 0
        used, observed_limit = accepted
        previous = state.observed_counts.get(action_name)
        pending_records = self._eligible_pending_records(action_name)
        baselines = []
        for _key, record in pending_records:
            baseline = record.get("baseline")
            if isinstance(baseline, (list, tuple)) and baseline:
                baseline_used = self._record_baseline_used(record)
                if baseline_used is not None:
                    baselines.append(max(0, baseline_used))
            else:
                baselines.append(lower_bound)
        # Before any trusted snapshot, use the oldest eligible pending baseline;
        # afterwards measure every delta from the trusted snapshot itself.
        trusted_base = min(baselines, default=lower_bound) if previous is None else previous[0]
        positive_delta = max(0, used - trusted_base)
        state.observed_counts[action_name] = (used, observed_limit)
        # 先按区间可行性（EDF 覆盖）回收已被旧可信快照吞掉的延迟本地完成记录，
        # 再按本次真实 HUD 差值 (positive_delta) 逐条结算剩余 pending；两阶段
        # 都遵守「一次真实计数增长最多对应一条记录」，防止多条未决记录重复认领。
        settled = self._settle_covered_pending(action_name, pending_records, previous)
        settled += self._settle_pending_by_delta(
            pending_records,
            (used, observed_limit),
            lower_bound=lower_bound,
            positive_delta=positive_delta,
        )
        if previous is None or used > previous[0]:
            # Keep the delta opportunity so later snapshots cannot credit it twice.
            for _key, record in pending_records:
                if record.get("state") != CollectionActionState.SETTLED.value:
                    record["snapshot_seen"] = int(used)
        self.save()
        return settled

    def _admit_count_snapshot(
        self, action_name, observed, lower_bound, *, confirmed_limit=False,
    ) -> tuple[int, int] | None:
        """Validate external count evidence against outstanding reservations and trusted history."""
        if observed is None or action_name not in VALID_ACTION_NAMES or len(observed) != 2:
            return None
        try:
            used, observed_limit = int(observed[0]), int(observed[1])
        except (TypeError, ValueError):
            return None
        if observed_limit <= 0 or used < lower_bound or used < 0 or used > observed_limit:
            return None
        state = self._require_state()
        previous = state.observed_counts.get(action_name)
        if previous is not None and used < previous[0]:
            return None
        reservations = [
            record for record in state.action_records.values()
            if record.get("action") == action_name and record.get("reservation")
        ]
        conflicting = False
        for record in reservations:
            baseline = record.get("baseline")
            if baseline is not None and baseline[1] != observed_limit:
                conflicting = True
            if baseline is None and previous is not None and previous[1] != observed_limit:
                conflicting = True
        if conflicting:
            # Independent capacity evidence may settle completed casts only
            # when every reserved unit is accounted for by the exact delta.
            if (
                not confirmed_limit or previous is None
                or any(record.get("retry_reserve") for record in reservations)
                or used != previous[0] + len(reservations)
                or len(reservations) != self.pending_count(action_name)
            ):
                return None
            for record in reservations:
                baseline = record.get("baseline")
                if (
                    not record.get("local_done") or not record.get("pending")
                    or record.get("source") != "click" or baseline is None
                    or baseline[1] != previous[1]
                    or not previous[0] <= baseline[0] < used
                ):
                    return None
        return used, observed_limit

    @staticmethod
    def _settle_action_record(record: dict, observed: tuple[int, int]) -> None:
        record.update(
            state=CollectionActionState.SETTLED.value,
            status=CollectionActionState.SETTLED.value,
            pending=False,
            reservation=False,
            observed=list(observed),
        )

    @staticmethod
    def _claims_can_fit(claims: list[tuple[int, int]]) -> bool:
        """Fit each settlement to a distinct consumed unit (earliest deadline first)."""
        occupied: set[int] = set()
        for end, start in sorted(claims):
            unit = next(
                (value for value in range(max(0, start) + 1, end + 1) if value not in occupied),
                None,
            )
            if unit is None:
                return False
            occupied.add(unit)
        return True

    def _covered_pending_claims(
        self, action_name: str, record: dict[str, object], previous: tuple[int, int],
        baseline_used: int,
    ) -> list[tuple[int, int]]:
        state = self._require_state()
        claims = [(previous[0], baseline_used)]
        history = (*state.action_records.values(), *state.archived_action_records.values())
        for other in history:
            outcome = (
                other.get("previous_state") if other.get("state") == "archived"
                else other.get("state")
            )
            if (
                other.get("action") != action_name
                or other.get("daily_key") != state.daily_key
                or other.get("count_epoch", "") != record.get("count_epoch", "")
                or outcome != CollectionActionState.SETTLED.value
            ):
                continue
            evidence = other.get("observed")
            if not (isinstance(evidence, (list, tuple)) and len(evidence) == 2):
                continue
            origin = other.get("baseline")
            try:
                start = int(origin[0]) if isinstance(origin, (list, tuple)) and origin else 0
                claims.append((int(evidence[0]), start))
            except (TypeError, ValueError, IndexError):
                continue
        return claims

    def _settle_covered_pending(self, action_name, pending_records, previous) -> int:
        """Recover delayed local verdicts using distinct units from an earlier trusted count."""
        if previous is None:
            return 0
        settled = 0
        for _key, record in pending_records:
            seen = record.get("snapshot_seen")
            try:
                if seen is not None and int(seen) >= previous[0]:
                    continue
            except (TypeError, ValueError):
                continue
            baseline_used = self._record_baseline_used(record)
            if baseline_used is None or baseline_used >= previous[0]:
                continue
            # 将当前记录与当日同周期已结算记录的 [baseline+1, observed] 区间一起
            # 做 EDF 可行性匹配，只有能为每条记录分配互不重叠的真实消耗计数单元时才放行，
            # 避免单次 HUD 增长被两条未决记录重复认领。
            claims = self._covered_pending_claims(action_name, record, previous, baseline_used)
            if not self._claims_can_fit(claims):
                continue
            self._settle_action_record(record, previous)
            settled += 1
        return settled

    def pending_count(self, action: str | None = None) -> int:
        records = self.pending_action_records()
        if action is None:
            return len(records)
        action_name = self._action_name(action)
        return sum(str(record.get("action", "")) == action_name for record in records)

    def mark_target(
        self,
        card_id: str,
        target_key: str,
        *,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        """Commit one collection target for a card.

        Returns True for a newly completed map, False for a duplicate.
        Daily consumption belongs to action records, not map completion.
        """

        state = self._require_state()
        if card_id not in VALID_CARD_IDS:
            raise ValueError(f"invalid collection card: {card_id}")
        target_key = str(target_key)
        if target_key not in VALID_TARGET_KEYS[card_id]:
            raise ValueError(f"invalid collection target: {card_id}/{target_key}")
        completed = state.completed_targets(card_id)
        if not self._target_actions_ready(
            card_id,
            target_key,
            required_actions=required_actions,
        ):
            raise RuntimeError(
                f"{card_id}/{target_key} requires durable local action records"
            )
        newly_completed = target_key not in completed
        completed.add(target_key)
        state.cards[card_id] = sorted(completed)
        self._cover_action_records(card_id, target_key)
        self.save()
        return newly_completed

    def _target_actions_ready(
        self,
        card_id: str,
        target_key: str,
        *,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        required = {"吸收"}
        if target_key in {
            CollectionMapRole.BATTLE_AREA_1.value,
            CollectionMapRole.BATTLE_AREA_2.value,
        }:
            required = set(_normalize_action_policy(required_actions))
        state = self._require_state()
        accepted_states = {
            CollectionActionState.PREEXISTING_USED.value,
            CollectionActionState.LOCAL_DONE.value,
            CollectionActionState.PENDING.value,
            CollectionActionState.SETTLED.value,
        }
        for action in required:
            if self.weekly_action_complete(card_id, target_key, action):
                continue
            record = state.action_records.get(
                self.action_key(card_id, target_key, action)
            )
            if record is None:
                return False
            # BLOCKED/VOID 不在 accepted_states 中，已由状态检查排除，无需重复黑名单。
            if (
                str(record.get("state", "")) not in accepted_states
                or not bool(record.get("local_done", False))
                or bool(record.get("needs_review", False))
            ):
                return False
        return True

    def _cover_action_records(self, card_id: str, target_key: str) -> None:
        state = self._require_state()
        for record in state.action_records.values():
            if (
                str(record.get("card_id", "")) == str(card_id)
                and str(record.get("map_role", "")) == str(target_key)
                and bool(record.get("local_done", False))
            ):
                record["covered"] = True
                record["reservation"] = bool(record.get("pending", False))

    def card_actions_complete(
        self,
        card_id: str,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        if card_id not in VALID_CARD_IDS:
            return False
        required = _normalize_action_policy(required_actions)
        return all(
            self._target_actions_ready(
                card_id,
                target_key,
                required_actions=required,
            )
            for target_key in VALID_TARGET_KEYS[card_id]
        )

    def mark_card_verified(
        self,
        card_id: str,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        if card_id not in VALID_CARD_IDS:
            raise ValueError(f"invalid collection card: {card_id}")
        state = self._require_state()
        if not state.card_complete(card_id):
            raise RuntimeError("collection card targets are incomplete")
        required = _normalize_action_policy(required_actions)
        if not self.card_actions_complete(card_id, required):
            raise RuntimeError("collection card action evidence is incomplete")
        if required == VALID_ACTION_NAMES:
            if card_id in state.verified_cards:
                return False
            state.verified_cards.append(card_id)
            state.verified_cards.sort()
        else:
            policy_key = _action_policy_key(required)
            cards = state.verified_card_policies.setdefault(policy_key, [])
            if card_id in cards:
                return False
            cards.append(card_id)
            cards.sort()
        self.save()
        return True

    def mark_card_visual_complete(
        self,
        card_id: str,
        required_actions: Iterable[str] | None = None,
    ) -> bool:
        """Persist a card-menu visual completion as explicit evidence.

        The card-menu probe proves the card is complete but cannot associate
        its icons with durable per-map action records.  Keep that provenance
        explicit instead of fabricating consumed actions; the three target
        keys and the verified-card marker are persisted atomically.
        """

        if card_id not in VALID_CARD_IDS:
            raise ValueError(f"invalid collection card: {card_id}")
        state = self._require_state()
        if card_id in ABSORB_ONLY_VERIFIED_CARD_IDS:
            changed = not state.card_visually_complete(card_id)
            state.visual_completions[card_id] = "吸收"
            self.save()
            return changed
        required = _normalize_action_policy(required_actions)
        target_keys = VALID_TARGET_KEYS[card_id]
        state.cards[card_id] = sorted(target_keys)
        if required == VALID_ACTION_NAMES:
            changed = card_id not in state.verified_cards
            if card_id not in state.verified_cards:
                state.verified_cards.append(card_id)
                state.verified_cards.sort()
        else:
            policy_key = _action_policy_key(required)
            cards = state.verified_card_policies.setdefault(policy_key, [])
            changed = card_id not in cards
            if card_id not in cards:
                cards.append(card_id)
                cards.sort()
        self.save()
        return changed

    def mark_depleted_today(self, requirements: dict[str, int] | None = None) -> None:
        """Record that daily collection budget could not satisfy required casts.

        @param requirements Action -> required cast count; None marks an unexplained stop.
        @returns None.
        """
        state = self._require_state()
        if not requirements:
            state.depleted_requirements = None
        elif not state.depleted_today or state.depleted_requirements is not None:
            if state.depleted_requirements is None:
                state.depleted_requirements = {}
            for action, amount in requirements.items():
                state.depleted_requirements[action] = max(
                    amount, state.depleted_requirements.get(action, 0),
                )
        state.depleted_today = True
        self.save()

    def mark_favorites_built(self) -> None:
        state = self._require_state()
        if state.completed_favorite_cards != VALID_FAVORITE_SHOP_IDS:
            raise RuntimeError("favorite cartridge rebuild is incomplete")
        state.favorite_week = state.weekly_key
        self.save()

    def mark_favorite_card(self, shop_id: str) -> bool:
        if shop_id not in VALID_FAVORITE_SHOP_IDS:
            raise ValueError(f"invalid favorite shop: {shop_id}")
        state = self._require_state()
        completed = state.completed_favorite_cards
        if shop_id in completed:
            return False
        completed.add(shop_id)
        state.favorite_cards = sorted(completed)
        self.save()
        return True

    def clear_favorite_cards(self) -> None:
        state = self._require_state()
        state.favorite_cards = []
        state.favorite_week = ""
        self.save()

    def favorite_card_complete(self, shop_id: str) -> bool:
        return shop_id in self._require_state().completed_favorite_cards

    def mark_cooking_recipe_complete(self, recipe: str) -> bool:
        recipe = str(recipe)
        if recipe not in DEFAULT_RECIPES:
            raise ValueError(f"invalid cooking recipe: {recipe}")
        state = self._require_state()
        completed = state.completed_cooking_recipes
        if recipe in completed:
            return False
        completed.add(recipe)
        state.cooking_recipes = [value for value in DEFAULT_RECIPES if value in completed]
        state.cooking_week = (
            state.weekly_key if completed == set(DEFAULT_RECIPES) else ""
        )
        self.save()
        return True

    def cooking_recipe_complete(self, recipe: str) -> bool:
        return str(recipe) in self._require_state().completed_cooking_recipes

    def should_rebuild_favorites(self, every_run: bool = False) -> bool:
        """Check whether shop favorite cartridges need to be rebuilt.

        @param every_run Force rebuilding regardless of weekly completion state.
        @returns True when forced, week rolled over, or favorite set is incomplete.
        """
        state = self._require_state()
        return (
            every_run
            or state.favorite_week != state.weekly_key
            or state.completed_favorite_cards != VALID_FAVORITE_SHOP_IDS
        )

    def should_cook(
        self,
        every_run: bool = False,
        recipes: list[str] | tuple[str, ...] | None = None,
    ) -> bool:
        """Check whether any selected cooking recipe still needs to run this week.

        @param every_run Force cooking even when recipes are already recorded complete.
        @param recipes Recipe names to inspect; None uses DEFAULT_RECIPES.
        @returns True if at least one selected recipe should be cooked.
        """
        state = self._require_state()
        selected = tuple(DEFAULT_RECIPES if recipes is None else recipes)
        if not selected:
            return False
        return every_run or any(
            str(recipe) not in state.completed_cooking_recipes
            for recipe in selected
        )

    def _require_state(self) -> ProgressState:
        if self.state is None:
            return self.load()
        return self.state
