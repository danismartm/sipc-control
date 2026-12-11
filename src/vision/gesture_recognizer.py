"""Reconocimiento geométrico de gestos, cálculo de orientación y suavizado temporal."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from src.config import (
    Gesture,
    HandState,
    PLAYFIELD_BOTTOM,
    PLAYFIELD_LEFT,
    PLAYFIELD_RIGHT,
    PLAYFIELD_TOP,
)

# Índices clave de los 21 landmarks de MediaPipe Hands
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

PALM_INDICES = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
FINGER_TRIPLES = (
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),
)


def _get_xyz(landmark: Any) -> tuple[float, float, float]:
    """Extrae (x, y, z) de un landmark de MediaPipe, tupla o diccionario."""
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return (float(landmark.x), float(landmark.y), float(getattr(landmark, "z", 0.0)))
    if isinstance(landmark, dict):
        return (
            float(landmark["x"]),
            float(landmark["y"]),
            float(landmark.get("z", 0.0)),
        )
    if len(landmark) >= 3:
        return (float(landmark[0]), float(landmark[1]), float(landmark[2]))
    return (float(landmark[0]), float(landmark[1]), 0.0)


def _dist2d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Distancia euclídea 2D entre dos puntos normalizados."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def extract_landmarks_tuples(landmarks: Sequence[Any]) -> list[tuple[float, float, float]]:
    """Convierte una secuencia de 21 landmarks a tuplas (x, y, z)."""
    return [_get_xyz(lm) for lm in landmarks]


def compute_palm_center(
    landmarks: Sequence[Any],
    width: int,
    height: int,
    clamp_to_playfield: bool = True,
) -> tuple[float, float]:
    """Calcula el centro de la palma promediando los 5 nodos estructurales."""
    pts = [_get_xyz(landmarks[i]) for i in PALM_INDICES]
    nx = sum(p[0] for p in pts) / len(pts)
    ny = sum(p[1] for p in pts) / len(pts)

    # Pequeño mapeo con margen para alcanzar cómodamente todos los bordes de la ventana
    margin = 0.08
    nx = (nx - margin) / (1.0 - 2.0 * margin)
    ny = (ny - margin) / (1.0 - 2.0 * margin)

    px = nx * width
    py = ny * height
    if clamp_to_playfield:
        px = max(float(PLAYFIELD_LEFT + 28), min(float(PLAYFIELD_RIGHT - 28), px))
        py = max(float(PLAYFIELD_TOP + 24), min(float(PLAYFIELD_BOTTOM - 24), py))
    return (px, py)


def compute_pinch_point(landmarks: Sequence[Any], width: int, height: int) -> tuple[float, float]:
    """Calcula el punto medio entre la punta del pulgar (4) y el índice (8)."""
    thumb = _get_xyz(landmarks[THUMB_TIP])
    index = _get_xyz(landmarks[INDEX_TIP])
    mx = 0.5 * (thumb[0] + index[0])
    my = 0.5 * (thumb[1] + index[1])
    margin = 0.08
    mx = (mx - margin) / (1.0 - 2.0 * margin)
    my = (my - margin) / (1.0 - 2.0 * margin)
    px = max(float(PLAYFIELD_LEFT + 12), min(float(PLAYFIELD_RIGHT - 12), mx * width))
    py = max(float(PLAYFIELD_TOP + 12), min(float(PLAYFIELD_BOTTOM - 12), my * height))
    return (px, py)


def compute_hand_orientation(landmarks: Sequence[Any]) -> float:
    """Devuelve el ángulo de la mano en radianes (+y abajo, 0 = vertical hacia arriba).

    Usa el vector desde la muñeca (0) hasta la base del dedo corazón (9),
    de modo que una mano erguida produce ~0 rad (pala horizontal) y una inclinación
    horaria produce ángulos positivos coherentes con Pymunk en coordenadas Pygame.
    """
    wrist = _get_xyz(landmarks[WRIST])
    middle_mcp = _get_xyz(landmarks[MIDDLE_MCP])
    dx = middle_mcp[0] - wrist[0]
    dy = middle_mcp[1] - wrist[1]
    if math.hypot(dx, dy) < 1e-6:
        return 0.0
    return math.atan2(dy, dx) + math.pi * 0.5


def unwrap_angle(prev_angle: float, target_angle: float) -> float:
    """Ajusta target_angle al múltiplo de 2*pi más cercano a prev_angle."""
    delta = (target_angle - prev_angle + math.pi) % (2.0 * math.pi) - math.pi
    return prev_angle + delta


def _finger_extended(
    pts: Sequence[tuple[float, float, float]],
    mcp_idx: int,
    pip_idx: int,
    tip_idx: int,
    palm_size: float,
) -> bool:
    """Determina si un dedo está extendido de forma invariante a escala y rotación."""
    wrist = pts[WRIST]
    mcp = pts[mcp_idx]
    pip = pts[pip_idx]
    tip = pts[tip_idx]

    d_tip_wrist = _dist2d(tip, wrist)
    d_pip_wrist = _dist2d(pip, wrist)
    d_tip_mcp = _dist2d(tip, mcp)
    d_pip_mcp = _dist2d(pip, mcp)

    return (
        d_tip_wrist > d_pip_wrist * 1.10
        and d_tip_mcp > d_pip_mcp * 1.05
        and d_tip_wrist > palm_size * 1.15
    )


def classify_gesture(landmarks: Sequence[Any]) -> Gesture:
    """Clasifica el gesto de la mano a partir de los 21 puntos clave de MediaPipe."""
    if len(landmarks) < 21:
        return Gesture.NONE

    pts = [_get_xyz(lm) for lm in landmarks]
    wrist = pts[WRIST]
    middle_mcp = pts[MIDDLE_MCP]
    palm_size = _dist2d(wrist, middle_mcp)
    if palm_size < 1e-5:
        return Gesture.NONE

    index_ext, middle_ext, ring_ext, pinky_ext = [
        _finger_extended(pts, mcp, pip, tip, palm_size)
        for mcp, pip, tip in FINGER_TRIPLES
    ]
    extended_four = sum((index_ext, middle_ext, ring_ext, pinky_ext))

    # Pulgar extendido (invariante a rotación comparando con la palma)
    thumb_tip = pts[THUMB_TIP]
    thumb_mcp = pts[THUMB_MCP]
    pinky_mcp = pts[PINKY_MCP]
    index_mcp = pts[INDEX_MCP]
    thumb_ext = (
        _dist2d(thumb_tip, pinky_mcp) > palm_size * 0.90
        and _dist2d(thumb_tip, thumb_mcp) > palm_size * 0.45
        and _dist2d(thumb_tip, index_mcp) > palm_size * 0.35
    )

    # 1. PINCH: pulgar (4) e índice (8) juntos (tanto pinza cerrada como signo OK)
    pinch_ratio = _dist2d(thumb_tip, pts[INDEX_TIP]) / palm_size
    index_reach = _dist2d(pts[INDEX_TIP], index_mcp) / palm_size
    if pinch_ratio < 0.34 and (index_reach > 0.50 or middle_ext or ring_ext):
        return Gesture.PINCH

    # 2. THUMBS_UP: 4 dedos cerrados, pulgar extendido claramente por encima de la mano
    if extended_four == 0 and thumb_ext:
        thumb_vertical = thumb_tip[1] < thumb_mcp[1] - palm_size * 0.25
        thumb_clear = _dist2d(thumb_tip, middle_mcp) > palm_size * 0.65
        if thumb_vertical and thumb_clear:
            return Gesture.THUMBS_UP

    # 3. FIST: los 4 dedos cerrados y el pulgar recogido o sin postura de pulgar arriba
    if extended_four == 0:
        return Gesture.FIST

    # 4. PEACE: índice y corazón extendidos, anular y meñique recogidos
    if index_ext and middle_ext and not ring_ext and not pinky_ext:
        return Gesture.PEACE

    # 5. OPEN_PALM: al menos 3 dedos extendidos
    if extended_four >= 3:
        return Gesture.OPEN_PALM

    return Gesture.OPEN_PALM if extended_four >= 2 else Gesture.FIST


class GestureStabilizer:
    """Filtro de histéresis temporal para evitar parpadeos entre gestos."""

    def __init__(self, confirm_frames: int = 4, pinch_release_frames: int = 2) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.pinch_release_frames = max(1, pinch_release_frames)
        self._current: Gesture = Gesture.OPEN_PALM
        self._candidate: Gesture = Gesture.OPEN_PALM
        self._streak: int = 0

    @property
    def current(self) -> Gesture:
        return self._current

    def update(self, raw_gesture: Gesture) -> Gesture:
        """Actualiza la histéresis y devuelve el gesto estable."""
        if raw_gesture == self._current:
            self._candidate = raw_gesture
            self._streak = 0
            return self._current

        if raw_gesture == self._candidate:
            self._streak += 1
        else:
            self._candidate = raw_gesture
            self._streak = 1

        threshold = (
            self.pinch_release_frames
            if self._current == Gesture.PINCH and raw_gesture != Gesture.PINCH
            else self.confirm_frames
        )
        if self._streak >= threshold:
            self._current = self._candidate
            self._streak = 0
        return self._current


class HandSmoother:
    """Suavizador exponencial por mano para posición, ángulo continuo y velocidad."""

    def __init__(
        self,
        alpha_pos: float = 0.45,
        alpha_angle: float = 0.40,
        max_speed: float = 2200.0,
    ) -> None:
        self.alpha_pos = alpha_pos
        self.alpha_angle = alpha_angle
        self.max_speed = max_speed
        self._pos: dict[int, tuple[float, float]] = {}
        self._angle: dict[int, float] = {}
        self._stabilizers: dict[int, GestureStabilizer] = {}

    def reset_hand(self, hand_id: int) -> None:
        """Limpia la memoria de suavizado cuando una mano desaparece."""
        self._pos.pop(hand_id, None)
        self._angle.pop(hand_id, None)
        self._stabilizers.pop(hand_id, None)

    def prune_missing(self, active_ids: Iterable[int]) -> None:
        """Elimina estado antiguo de manos que ya no están en escena."""
        active = set(active_ids)
        for hid in list(self._pos.keys()):
            if hid not in active:
                self.reset_hand(hid)

    def update(
        self,
        hand_id: int,
        handedness: str,
        raw_pos: tuple[float, float],
        raw_angle: float,
        raw_gesture: Gesture,
        dt: float,
        confidence: float = 1.0,
        pinch_point: tuple[float, float] | None = None,
        landmarks_norm: list[tuple[float, float, float]] | None = None,
    ) -> HandState:
        """Aplica suavizado exponencial y devuelve el HandState actualizado."""
        dt = max(1e-3, dt)
        if hand_id not in self._pos:
            pos = raw_pos
            angle = raw_angle
            vel = (0.0, 0.0)
            stabilizer = GestureStabilizer()
            stabilizer._current = raw_gesture
            self._stabilizers[hand_id] = stabilizer
        else:
            prev_x, prev_y = self._pos[hand_id]
            nx = prev_x + self.alpha_pos * (raw_pos[0] - prev_x)
            ny = prev_y + self.alpha_pos * (raw_pos[1] - prev_y)
            pos = (nx, ny)

            vx = (nx - prev_x) / dt
            vy = (ny - prev_y) / dt
            speed = math.hypot(vx, vy)
            if speed > self.max_speed:
                scale = self.max_speed / speed
                vx *= scale
                vy *= scale
            vel = (vx, vy)

            prev_ang = self._angle[hand_id]
            unwrapped = unwrap_angle(prev_ang, raw_angle)
            angle = prev_ang + self.alpha_angle * (unwrapped - prev_ang)
            stabilizer = self._stabilizers[hand_id]

        self._pos[hand_id] = pos
        self._angle[hand_id] = angle
        stable_gesture = stabilizer.update(raw_gesture)

        return HandState(
            hand_id=hand_id,
            handedness=handedness,
            position=pos,
            angle=angle,
            raw_angle=raw_angle,
            velocity=vel,
            gesture=stable_gesture,
            confidence=confidence,
            pinch_point=pinch_point if pinch_point is not None else pos,
            landmarks_norm=landmarks_norm or [],
        )
