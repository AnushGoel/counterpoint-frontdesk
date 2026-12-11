"""Shared fixtures. Session-scoped because loading a domain saturates the KB."""

from __future__ import annotations

from pathlib import Path

import pytest

from counterpoint.contracts import (
    CommittedWork,
    DayType,
    LocalEvent,
    QueuedOrder,
    Scenario,
    Weather,
    WorkItem,
)
from counterpoint.integration import FrontDeskSystem
from counterpoint.kr import KnowledgeBase

REPO_ROOT = Path(__file__).resolve().parents[1]
CAFE = REPO_ROOT / "domains" / "cafe.yaml"
DELI = REPO_ROOT / "domains" / "deli.yaml"


@pytest.fixture(scope="session")
def cafe_path() -> Path:
    return CAFE


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase.from_yaml(CAFE)


@pytest.fixture(scope="session")
def deli_kb() -> KnowledgeBase:
    return KnowledgeBase.from_yaml(DELI)


@pytest.fixture(scope="session")
def system() -> FrontDeskSystem:
    return FrontDeskSystem(CAFE)


@pytest.fixture
def scenario(system: FrontDeskSystem) -> Scenario:
    return Scenario(
        day_type=DayType.WEEKDAY,
        weather=Weather.COLD_WET,
        local_event=LocalEvent.NONE,
        minute=95,
        queue_depth=6,
        staff_available=2,
        stock={item: 2 for item in system.profiles},
    )


@pytest.fixture
def queue() -> list[QueuedOrder]:
    return [
        QueuedOrder("o1", ("latte", "croissant"), 0),
        QueuedOrder("o2", ("americano", "ham_cheese_croissant"), 15),
        QueuedOrder("o3", ("cappuccino",), 30),
        QueuedOrder("o4", ("matcha_latte", "lemon_tart"), 45),
    ]


@pytest.fixture
def committed() -> CommittedWork:
    """A small, mixed-station work set that fits comfortably in the node budget."""
    specs = [
        ("w1", "latte", "steam", 95, "o1", 0, "hot_drink"),
        ("w2", "croissant", "counter", 25, "o1", 0, "pastry"),
        ("w3", "americano", "bar", 50, "o2", 0, "hot_drink"),
        ("w4", "ham_cheese_croissant", "oven", 150, "o2", 0, "savoury"),
        ("w5", "cappuccino", "steam", 95, "o3", 20, "hot_drink"),
        ("w6", "drip_coffee", "counter", 20, "o3", 20, "hot_drink"),
        ("w7", "espresso", "bar", 45, "o4", 35, "hot_drink"),
        ("w8", "lemon_tart", "counter", 30, "o4", 35, "cake"),
    ]
    return CommittedWork(
        work=tuple(WorkItem(*spec) for spec in specs),
        station_parallelism={"steam": 1, "bar": 1, "counter": 1, "oven": 2},
        station_changeover={"steam": 15, "bar": 20, "counter": 0, "oven": 45},
        service_level_seconds=300,
    )
