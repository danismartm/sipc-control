"""Módulo de simulación física 2D con Pymunk, colisiones y niveles."""

from src.physics.collisions import CollisionSystem, register_collision
from src.physics.levels import CAMPAIGN_LEVELS, load_level, load_sandbox
from src.physics.world import (
    BlockEntity,
    BumperEntity,
    DebrisEntity,
    DynamicHandController,
    GoalEntity,
    HazardEntity,
    OrbEntity,
    PhysicsWorld,
    PortalEntity,
)

__all__ = [
    "BlockEntity",
    "BumperEntity",
    "CAMPAIGN_LEVELS",
    "CollisionSystem",
    "DebrisEntity",
    "DynamicHandController",
    "GoalEntity",
    "HazardEntity",
    "OrbEntity",
    "PhysicsWorld",
    "PortalEntity",
    "load_level",
    "load_sandbox",
    "register_collision",
]
