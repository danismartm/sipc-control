"""Captura asíncrona de webcam, inferencia MediaPipe Hands y fallback de ratón."""

from __future__ import annotations

import math
import threading
import time
from typing import Optional

import cv2
import numpy as np

from src.config import Gesture, HEIGHT, HandState, WIDTH
from src.vision.gesture_recognizer import (
    HandSmoother,
    classify_gesture,
    compute_hand_orientation,
    compute_palm_center,
    compute_pinch_point,
    extract_landmarks_tuples,
)

try:
    import mediapipe as mp
except Exception:  # pragma: no cover - entorno sin mediapipe
    mp = None


def build_mouse_hand_state(
    position: tuple[float, float],
    angle: float,
    prev_position: tuple[float, float],
    dt: float,
    gesture: Gesture,
) -> HandState:
    """Construye un HandState sintético a partir de ratón y teclado (modo fallback)."""
    dt = max(1e-3, dt)
    vx = max(-2200.0, min(2200.0, (position[0] - prev_position[0]) / dt))
    vy = max(-2200.0, min(2200.0, (position[1] - prev_position[1]) / dt))
    return HandState(
        hand_id=0,
        handedness="Right",
        position=position,
        angle=angle,
        raw_angle=angle,
        velocity=(vx, vy),
        gesture=gesture,
        confidence=1.0,
        pinch_point=position,
        landmarks_norm=[],
    )


class HandTracker:
    """Hilo dedicado para leer la webcam y extraer manos con MediaPipe."""

    def __init__(
        self,
        camera_index: int = 0,
        max_num_hands: int = 2,
        sim_width: int = WIDTH,
        sim_height: int = HEIGHT,
        enabled: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.max_num_hands = max_num_hands
        self.sim_width = sim_width
        self.sim_height = sim_height
        self.enabled = enabled

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._hands_list: list[HandState] = []
        self._frame_rgb: Optional[np.ndarray] = None
        self._annotated_rgb: Optional[np.ndarray] = None
        self._available: bool = False
        self._status_message: str = "Cámara desactivada" if not enabled else "Iniciando cámara..."
        self._smoother = HandSmoother()

    @property
    def available(self) -> bool:
        with self._lock:
            return self._available

    @property
    def status_message(self) -> str:
        with self._lock:
            return self._status_message

    def start(self) -> bool:
        """Arranca el hilo de captura si la cámara y MediaPipe están disponibles."""
        if not self.enabled:
            with self._lock:
                self._available = False
                self._status_message = "Modo teclado/ratón activo (--no-camera)"
            return False

        if mp is None or not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
            with self._lock:
                self._available = False
                self._status_message = "MediaPipe Hands (solutions) no disponible en este entorno"
            return False

        if self._thread is not None and self._thread.is_alive():
            return self.available

        # Abrir VideoCapture en el hilo principal para permitir la autorización de AVFoundation en macOS
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            with self._lock:
                self._available = False
                self._status_message = "No se pudo abrir la webcam — usando modo ratón"
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        with self._lock:
            self._available = True
            self._status_message = "Cámara activa (MediaPipe Hands)"

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cap,),
            name="HandTracker",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """Detiene limpiamente el hilo de captura y libera recursos."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def get_latest(self) -> tuple[list[HandState], Optional[np.ndarray], Optional[np.ndarray]]:
        """Devuelve (lista_de_manos, frame_rgb_limpio, frame_rgb_anotado)."""
        with self._lock:
            return (
                list(self._hands_list),
                None if self._frame_rgb is None else self._frame_rgb.copy(),
                None if self._annotated_rgb is None else self._annotated_rgb.copy(),
            )

    def _run_loop(self, cap: cv2.VideoCapture) -> None:
        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
        mp_styles = mp.solutions.drawing_styles

        hands_model = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_num_hands,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.58,
        )

        prev_time = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    time.sleep(0.02)
                    continue

                now = time.perf_counter()
                dt = max(1e-3, now - prev_time)
                prev_time = now

                # Efecto espejo para interacción natural frente a pantalla
                frame_bgr = cv2.flip(frame_bgr, 1)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = hands_model.process(frame_rgb)
                frame_rgb.flags.writeable = True

                annotated = frame_rgb.copy()
                detected_states: list[HandState] = []

                if results.multi_hand_landmarks:
                    handedness_list = results.multi_handedness or []
                    active_ids: list[int] = []

                    # Asignamos IDs estables por lateralidad cuando no hay duplicados
                    used_ids: set[int] = set()
                    for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                        label = "Right"
                        conf = 1.0
                        if idx < len(handedness_list) and handedness_list[idx].classification:
                            cls = handedness_list[idx].classification[0]
                            label = cls.label or "Right"
                            conf = float(cls.score)

                        preferred_id = 0 if label == "Right" else 1
                        hand_id = preferred_id if preferred_id not in used_ids else (1 - preferred_id)
                        used_ids.add(hand_id)
                        active_ids.append(hand_id)

                        lms = hand_lms.landmark
                        raw_pos = compute_palm_center(lms, self.sim_width, self.sim_height)
                        raw_angle = compute_hand_orientation(lms)
                        raw_gesture = classify_gesture(lms)
                        pinch_pt = compute_pinch_point(lms, self.sim_width, self.sim_height)
                        lms_tuples = extract_landmarks_tuples(lms)

                        state = self._smoother.update(
                            hand_id=hand_id,
                            handedness=label,
                            raw_pos=raw_pos,
                            raw_angle=raw_angle,
                            raw_gesture=raw_gesture,
                            dt=dt,
                            confidence=conf,
                            pinch_point=pinch_pt,
                            landmarks_norm=lms_tuples,
                        )
                        detected_states.append(state)

                        # Dibuja esqueleto, vector de orientación y etiqueta en la vista PiP
                        mp_draw.draw_landmarks(
                            annotated,
                            hand_lms,
                            mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style(),
                        )
                        self._draw_overlay_vector(annotated, lms_tuples, state)

                    self._smoother.prune_missing(active_ids)
                else:
                    self._smoother.prune_missing(())

                with self._lock:
                    self._hands_list = detected_states
                    self._frame_rgb = frame_rgb
                    self._annotated_rgb = annotated
        finally:
            hands_model.close()
            cap.release()

    @staticmethod
    def _draw_overlay_vector(
        frame_rgb: np.ndarray,
        lms: list[tuple[float, float, float]],
        state: HandState,
    ) -> None:
        """Dibuja el eje muñeca->palma y la etiqueta del gesto sobre el preview PiP."""
        h, w, _ = frame_rgb.shape
        w_pt = (int(lms[0][0] * w), int(lms[0][1] * h))
        m_pt = (int(lms[9][0] * w), int(lms[9][1] * h))
        cv2.arrowedLine(frame_rgb, w_pt, m_pt, (0, 235, 255), 3, tipLength=0.28)
        deg = math.degrees(state.angle)
        text = f"H{state.hand_id}: {state.gesture.name} ({deg:+.0f} deg)"
        tx = max(8, min(w - 220, m_pt[0] - 60))
        ty = max(24, m_pt[1] - 18)
        cv2.putText(frame_rgb, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
