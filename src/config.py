"""Configuración global, tipos compartidos, colores, colisiones y constantes del sistema."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Optional, Tuple


# --- Ventana y simulación ---
WIDTH: int = 1280
HEIGHT: int = 720
FPS: int = 60
PHYSICS_SUBSTEPS: int = 2
HUD_HEIGHT: int = 64
WALL_THICKNESS: int = 18

PLAYFIELD_LEFT: int = WALL_THICKNESS
PLAYFIELD_RIGHT: int = WIDTH - WALL_THICKNESS
PLAYFIELD_TOP: int = HUD_HEIGHT + WALL_THICKNESS // 2
PLAYFIELD_BOTTOM: int = HEIGHT - WALL_THICKNESS


# --- Paleta de colores (Neón / Laboratorio Cuántico) ---
Color = Tuple[int, int, int]

BG_DARK: Color = (12, 15, 28)
BG_GRID: Color = (24, 30, 52)
HUD_BG: Color = (18, 22, 38)
HUD_BORDER: Color = (58, 74, 118)
WALL_COLOR: Color = (64, 82, 130)

TEXT_PRIMARY: Color = (238, 244, 255)
TEXT_MUTED: Color = (148, 163, 194)
TEXT_ACCENT: Color = (94, 234, 212)

HAND_COLORS: tuple[Color, Color] = (
    (0, 229, 255),   # Mano 0: Cian neón
    (255, 77, 184),  # Mano 1: Magenta neón
)
FIST_GOLD: Color = (255, 208, 64)
PINCH_PURPLE: Color = (192, 132, 252)

ORB_CORE: Color = (125, 249, 255)
ORB_GOLD: Color = (255, 215, 85)
GOAL_COLOR: Color = (52, 211, 153)
HAZARD_COLOR: Color = (248, 81, 73)
BUMPER_COLOR: Color = (251, 146, 60)
PORTAL_A_COLOR: Color = (167, 139, 250)
PORTAL_B_COLOR: Color = (250, 204, 21)

BLOCK_COLORS: dict[int, Color] = {
    1: (56, 189, 248),   # Cristal azul (1 HP)
    2: (168, 85, 247),   # Reforzado violeta (2 HP)
    3: (244, 63, 94),    # Blindado carmesí (3 HP)
}


# --- Sistema de colisiones de Pymunk ---
class CollisionType(IntEnum):
    """Identificadores semánticos de colisión usados por Pymunk."""

    WALL = 1
    HAND_PADDLE = 2
    ENERGY_ORB = 3
    TARGET_BLOCK = 4
    GOAL_SENSOR = 5
    HAZARD = 6
    BUMPER = 7
    PORTAL_A = 8
    PORTAL_B = 9
    DEBRIS = 10


# Máscaras de bits para pymunk.ShapeFilter
CAT_WALL: int = 1 << 0
CAT_PADDLE: int = 1 << 1
CAT_ORB: int = 1 << 2
CAT_BLOCK: int = 1 << 3
CAT_SENSOR: int = 1 << 4
CAT_DEBRIS: int = 1 << 5


# --- Gestos reconocidos ---
class Gesture(str, Enum):
    """Gestos de mano soportados por el reconocedor geométrico."""

    NONE = "NONE"
    OPEN_PALM = "OPEN_PALM"
    PINCH = "PINCH"
    FIST = "FIST"
    PEACE = "PEACE"
    THUMBS_UP = "THUMBS_UP"

    @property
    def label_es(self) -> str:
        """Etiqueta legible en español para la interfaz."""
        return {
            Gesture.NONE: "Sin gesto",
            Gesture.OPEN_PALM: "Palma abierta (Deflector)",
            Gesture.PINCH: "Pinza (Agarrar)",
            Gesture.FIST: "Puño (Imán + Fuerza)",
            Gesture.PEACE: "Victoria (Lanzar Orbe)",
            Gesture.THUMBS_UP: "Pulgar arriba (Gravedad)",
        }[self]


# --- Presets de gravedad ---
GRAVITY_PRESETS: list[tuple[str, tuple[float, float]]] = [
    ("Tierra (Normal)", (0.0, 620.0)),
    ("Lunar (Baja)", (0.0, 220.0)),
    ("Gravedad Cero", (0.0, 0.0)),
    ("Invertida", (0.0, -480.0)),
]


@dataclass
class HandState:
    """Estado suavizado de una mano detectada (por cámara o fallback ratón)."""

    hand_id: int
    handedness: str
    position: tuple[float, float]
    angle: float
    raw_angle: float
    velocity: tuple[float, float]
    gesture: Gesture
    confidence: float = 1.0
    pinch_point: tuple[float, float] = (0.0, 0.0)
    landmarks_norm: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class CollisionEvent:
    """Evento emitido por los manejadores de colisión de Pymunk para efectos y sonido."""

    kind: str
    position: tuple[float, float]
    impulse: float = 0.0
    color: Color = TEXT_ACCENT
    text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
