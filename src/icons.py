"""Task icon names provided by the native Qt kit."""

from enum import StrEnum


class TaskIcon(StrEnum):
    ACCEPT = "check"
    BOOK_SHELF = "layers"
    CALENDAR = "calendar"
    CAR = "bolt"
    CERTIFICATE = "file"
    CHECKBOX = "tasks"
    COMPLETED = "check"
    DEVELOPER_TOOLS = "terminal"
    EDUCATION = "layers"
    FLAG = "play"
    GAME = "gamepad"
    GLOBE = "globe"
    HOME = "panel"
    LIBRARY = "layers"
    MAIL = "chat"
    PEOPLE = "users"
    POWER_BUTTON = "power"
    SEARCH = "search"
    SETTING = "gear"
    SHOPPING_CART = "layers"
    SPEED_HIGH = "bolt"
    SYNC = "refresh"
    TILES = "grid"


__all__ = ["TaskIcon"]
