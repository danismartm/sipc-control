"""Definición de los 3 niveles de campaña y el modo Sandbox libre."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.config import PLAYFIELD_BOTTOM, PLAYFIELD_LEFT, PLAYFIELD_RIGHT, PLAYFIELD_TOP

if TYPE_CHECKING:
    from src.physics.world import PhysicsWorld

CAMPAIGN_LEVELS: list[str] = [
    "Nivel 1: Rebote y Orientación",
    "Nivel 2: Portales y Precisión",
    "Nivel 3: Arena Cuántica",
]


def load_level(world: PhysicsWorld, level_index: int, reset_score: bool = False) -> None:
    """Carga uno de los 3 niveles progresivos de campaña."""
    world.clear_level_entities()
    if reset_score:
        world.score = 0

    idx = level_index % len(CAMPAIGN_LEVELS)
    world.mode = "campaign"
    world.level_index = idx
    world.level_name = CAMPAIGN_LEVELS[idx]
    world.auto_dispenser = True
    world.set_gravity_preset(0)
    # Limpiamos el evento de gravedad inicial para no ensuciar el arranque del nivel
    world.events.clear()

    if idx == 0:
        _build_level_1(world)
    elif idx == 1:
        _build_level_2(world)
    else:
        _build_level_3(world)


def load_sandbox(world: PhysicsWorld) -> None:
    """Carga el laboratorio abierto (Sandbox) con piezas apilables, portales y bumpers."""
    world.clear_level_entities()
    world.mode = "sandbox"
    world.level_name = "Sandbox Libre (Laboratorio 2D)"
    world.level_description = "Experimenta con gravedad, cajas dinámicas, portales y 2 manos"
    world.target_goals = 999
    world.auto_dispenser = False
    world.dispenser_pos = (640.0, 140.0)
    world.set_gravity_preset(0)
    world.events.clear()

    # Torre de cajas dinámicas en el centro-izquierda
    base_y = PLAYFIELD_BOTTOM - 26.0
    for row in range(3):
        for col in range(3 - row):
            x = 340.0 + col * 72.0 + row * 36.0
            y = base_y - row * 44.0
            world.spawn_block((x, y), width=64.0, height=38.0, hp=2, is_dynamic=True)

    # Pirámide de triángulos a la derecha
    world.spawn_triangle_crate((920.0, base_y))
    world.spawn_triangle_crate((980.0, base_y))
    world.spawn_triangle_crate((950.0, base_y - 54.0))

    # Dos bumpers y un par de portales
    world.spawn_bumper((640.0, 290.0), radius=30.0)
    world.spawn_bumper((820.0, 220.0), radius=26.0)
    world.spawn_portal_pair(
        (160.0, 240.0),
        (1110.0, 210.0),
        radius=34.0,
        exit_angle_a=0.2,
        exit_angle_b=math.pi - 0.2,
    )
    world.spawn_goal((1120.0, 440.0), radius=38.0)

    # Orbes iniciales
    world.spawn_orb((600.0, 160.0), velocity=(110.0, 40.0))
    world.spawn_orb((690.0, 160.0), velocity=(-90.0, 50.0), golden=True)


def _build_level_1(world: PhysicsWorld) -> None:
    world.level_description = "Usa la posición y ángulo de tu palma para dirigir los orbes a la meta verde"
    world.target_goals = 3
    world.dispenser_pos = (240.0, 145.0)

    # Meta en la esquina superior derecha
    world.spawn_goal((1100.0, 185.0), radius=42.0)

    # Rampa inclinada guía bajo la meta
    world.spawn_block((940.0, 285.0), width=170.0, height=20.0, hp=3, angle=-0.35)

    # Fila de cristales destructibles (1 HP) en el centro
    for i in range(4):
        world.spawn_block((500.0 + i * 98.0, 250.0), width=82.0, height=28.0, hp=1)

    # Bumpers elásticos para rebotes dinámicos
    world.spawn_bumper((370.0, 360.0), radius=28.0)
    world.spawn_bumper((770.0, 390.0), radius=28.0)

    # Dos orbes iniciales
    world.spawn_orb((240.0, 145.0), velocity=(130.0, 40.0))
    world.spawn_orb((520.0, 145.0), velocity=(-70.0, 50.0))


def _build_level_2(world: PhysicsWorld) -> None:
    world.level_description = "Atraviesa el portal violeta para sortear la barrera y evitar los peligros rojos"
    world.target_goals = 4
    world.dispenser_pos = (220.0, 145.0)

    # Meta protegida detrás de muro vertical en la zona derecha
    world.spawn_goal((1130.0, 210.0), radius=40.0)
    world.spawn_block((950.0, 220.0), width=24.0, height=230.0, hp=3)

    # Portales A (izquierda) -> B (arriba a la derecha tras la barrera)
    world.spawn_portal_pair(
        (160.0, 390.0),
        (1060.0, 130.0),
        radius=34.0,
        exit_angle_a=0.1,
        exit_angle_b=0.75,
    )

    # Bloques reforzados (2 HP) en el centro
    for i in range(3):
        world.spawn_block((480.0 + i * 115.0, 290.0), width=92.0, height=30.0, hp=2)

    world.spawn_bumper((640.0, 420.0), radius=30.0)

    # Peligros rojos en las esquinas inferiores
    world.spawn_hazard((PLAYFIELD_LEFT + 135.0, PLAYFIELD_BOTTOM - 20.0), width=180.0, height=22.0)
    world.spawn_hazard((PLAYFIELD_RIGHT - 135.0, PLAYFIELD_BOTTOM - 20.0), width=180.0, height=22.0)

    world.spawn_orb((220.0, 145.0), velocity=(90.0, 60.0))
    world.spawn_orb((450.0, 155.0), velocity=(-100.0, 30.0), golden=True)


def _build_level_3(world: PhysicsWorld) -> None:
    world.level_description = "Arena Cuántica: destruye la fortaleza, combina portales y encesta 5 orbes"
    world.target_goals = 5
    world.dispenser_pos = (640.0, 130.0)

    # Meta central superior elevada
    world.spawn_goal((640.0, 195.0), radius=40.0)

    # Fortaleza de bloques (2 y 3 HP) + algunos dinámicos
    world.spawn_block((520.0, 285.0), width=86.0, height=26.0, hp=2)
    world.spawn_block((640.0, 285.0), width=106.0, height=26.0, hp=3)
    world.spawn_block((760.0, 285.0), width=86.0, height=26.0, hp=2)
    world.spawn_block((360.0, 340.0), width=68.0, height=34.0, hp=1, is_dynamic=True)
    world.spawn_block((920.0, 340.0), width=68.0, height=34.0, hp=1, is_dynamic=True)

    # Triángulo de bumpers
    world.spawn_bumper((440.0, 415.0), radius=28.0)
    world.spawn_bumper((840.0, 415.0), radius=28.0)
    world.spawn_bumper((640.0, 480.0), radius=32.0)

    # Portales laterales que lanzan hacia la meta
    world.spawn_portal_pair(
        (130.0, 280.0),
        (1150.0, 280.0),
        radius=34.0,
        exit_angle_a=-0.4,
        exit_angle_b=math.pi + 0.4,
    )

    # Peligro central inferior
    world.spawn_hazard((640.0, PLAYFIELD_BOTTOM - 20.0), width=260.0, height=22.0)

    world.spawn_orb((320.0, 145.0), velocity=(140.0, 40.0))
    world.spawn_orb((960.0, 145.0), velocity=(-140.0, 40.0), golden=True)
