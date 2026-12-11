"""Controlador principal de aplicación: integra visión, física, renderizado y audio."""

from __future__ import annotations

import math
from typing import Optional

import pygame

from src.config import FPS, Gesture, HEIGHT, HandState, PHYSICS_SUBSTEPS, WIDTH
from src.physics.levels import load_level, load_sandbox
from src.physics.world import PhysicsWorld
from src.ui.audio import SoundEngine
from src.ui.renderer import Renderer
from src.vision.hand_tracker import HandTracker, build_mouse_hand_state


class Game:
    """Bucle de juego e interacción entre MediaPipe, Pymunk y Pygame."""

    def __init__(
        self,
        camera_index: int = 0,
        no_camera: bool = False,
        ar_mode: bool = False,
        mode: str = "campaign",
        level: int = 1,
        audio_enabled: bool = True,
    ) -> None:
        # Inicializar la cámara antes de Pygame para permitir la solicitud de permisos en el hilo principal
        self.tracker = HandTracker(camera_index=camera_index, enabled=not no_camera)
        self.tracker.start()

        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("SIPC Práctica 3 — Física 2D con MediaPipe y Pymunk")
        self.clock = pygame.time.Clock()

        self.world = PhysicsWorld()
        if mode == "sandbox":
            load_sandbox(self.world)
        else:
            load_level(self.world, max(0, level - 1), reset_score=True)

        self.renderer = Renderer(WIDTH, HEIGHT)
        self.sound = SoundEngine(enabled=audio_enabled)

        self.ar_mode = ar_mode
        self.show_pip = not no_camera
        self.debug_draw = False
        self.show_help = False
        self.force_mouse = no_camera
        self.running = True

        # Estado del fallback ratón/teclado
        self._mouse_pos: tuple[float, float] = (WIDTH * 0.5, HEIGHT * 0.72)
        self._prev_mouse_pos: tuple[float, float] = self._mouse_pos
        self._mouse_angle: float = 0.0
        self._mouse_gesture_override: Optional[Gesture] = None

    def close(self) -> None:
        """Libera la cámara y cierra Pygame de forma ordenada."""
        self.tracker.stop()
        pygame.quit()

    def handle_events(self) -> None:
        """Procesa eventos de teclado y ratón de Pygame."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.MOUSEWHEEL:
                self._mouse_angle += event.y * 0.14
            elif event.type == pygame.KEYDOWN:
                self._on_keydown(event.key)

    def _on_keydown(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_h:
            self.show_help = not self.show_help
        elif key == pygame.K_1:
            load_level(self.world, self.world.level_index, reset_score=False)
        elif key == pygame.K_2:
            load_sandbox(self.world)
        elif key == pygame.K_n:
            load_level(self.world, self.world.level_index + 1, reset_score=False)
        elif key == pygame.K_p:
            load_level(self.world, self.world.level_index - 1, reset_score=False)
        elif key == pygame.K_r:
            if self.world.mode == "sandbox":
                load_sandbox(self.world)
            else:
                load_level(self.world, self.world.level_index, reset_score=False)
        elif key == pygame.K_g:
            self.world.cycle_gravity()
            self.sound.play("gravity")
        elif key == pygame.K_b:
            self.ar_mode = not self.ar_mode
        elif key == pygame.K_c:
            self.show_pip = not self.show_pip
        elif key == pygame.K_d:
            self.debug_draw = not self.debug_draw
        elif key == pygame.K_k:
            self.force_mouse = not self.force_mouse
        elif key == pygame.K_m:
            self.sound.toggle_mute()
        elif key in (pygame.K_SPACE, pygame.K_o):
            px, py = self._mouse_pos
            self.world.spawn_orb((px, max(110.0, py - 90.0)), velocity=(0.0, 40.0))
            self.sound.play("spawn")
        elif key == pygame.K_x:
            px, py = self._mouse_pos
            self.world.spawn_block((px, max(120.0, py - 80.0)), width=64.0, height=38.0, hp=2, is_dynamic=True)
            self.sound.play("spawn")
        elif key == pygame.K_t:
            px, py = self._mouse_pos
            self.world.spawn_triangle_crate((px, max(120.0, py - 80.0)))
            self.sound.play("spawn")

    def _collect_input_hands(self, dt: float) -> tuple[list[HandState], Optional[object], Optional[object], str]:
        cam_hands, frame_rgb, annotated_rgb = self.tracker.get_latest()

        use_camera = (not self.force_mouse) and self.tracker.available
        if use_camera:
            if cam_hands:
                return (cam_hands, frame_rgb, annotated_rgb, f"MediaPipe ({len(cam_hands)} mano/s)")
            return ([], frame_rgb, annotated_rgb, "MediaPipe (esperando mano)")

        # Fallback ratón + teclado
        keys = pygame.key.get_pressed()
        if keys[pygame.K_q]:
            self._mouse_angle -= 2.6 * dt
        if keys[pygame.K_e]:
            self._mouse_angle += 2.6 * dt

        mx, my = pygame.mouse.get_pos()
        if mx == 0 and my == 0:
            mx, my = int(self._mouse_pos[0]), int(self._mouse_pos[1])
        self._prev_mouse_pos = self._mouse_pos
        self._mouse_pos = (float(mx), float(max(92, min(HEIGHT - 34, my))))

        buttons = pygame.mouse.get_pressed(3)
        gesture = Gesture.OPEN_PALM
        if buttons[0]:
            gesture = Gesture.PINCH
        elif buttons[2]:
            gesture = Gesture.FIST
        elif keys[pygame.K_v]:
            gesture = Gesture.PEACE

        hand = build_mouse_hand_state(
            position=self._mouse_pos,
            angle=self._mouse_angle,
            prev_position=self._prev_mouse_pos,
            dt=dt,
            gesture=gesture,
        )
        return ([hand], frame_rgb, annotated_rgb, "Ratón/Teclado (K)")

    def step_once(self, dt: float = 1.0 / FPS, simulated_hands: Optional[list[HandState]] = None) -> None:
        """Ejecuta un ciclo completo de eventos, física, audio y render."""
        self.handle_events()

        if simulated_hands is not None:
            hands = simulated_hands
            frame_rgb, annotated_rgb = None, None
            input_label = "Simulado"
        else:
            hands, frame_rgb, annotated_rgb, input_label = self._collect_input_hands(dt)

        events = self.world.step(dt, hands, substeps=PHYSICS_SUBSTEPS)
        for ev in events:
            self.sound.play(ev.kind)

        self.renderer.ingest_events(events)
        self.renderer.update_effects(dt, self.world.space.gravity)
        self.renderer.draw(
            self.screen,
            self.world,
            frame_rgb,
            annotated_rgb,
            ar_mode=self.ar_mode,
            show_pip=self.show_pip,
            debug_draw=self.debug_draw,
            show_help=self.show_help,
            input_label=input_label,
            fps=max(1.0, self.clock.get_fps() or FPS),
            camera_status=self.tracker.status_message,
            muted=self.sound.muted,
        )
        pygame.display.flip()

    def run(self, max_frames: Optional[int] = None) -> None:
        """Ejecuta el bucle principal hasta cerrar la ventana o alcanzar max_frames."""
        frames = 0
        try:
            while self.running:
                dt = min(0.05, max(1e-3, self.clock.tick(FPS) / 1000.0))
                self.step_once(dt)
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            self.close()
