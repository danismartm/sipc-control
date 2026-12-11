"""Pruebas unitarias y de integración para visión, física 2D, colisiones y UI."""

from __future__ import annotations

import math
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pymunk

from src.config import Gesture, HandState
from src.physics.levels import load_level, load_sandbox
from src.physics.world import PhysicsWorld
from src.ui.game import Game
from src.vision.gesture_recognizer import (
    HandSmoother,
    classify_gesture,
    compute_hand_orientation,
    compute_palm_center,
    unwrap_angle,
)


def _rotate_landmarks(
    pts: list[tuple[float, float, float]],
    angle_rad: float,
    origin: tuple[float, float] = (0.5, 0.5),
) -> list[tuple[float, float, float]]:
    """Rota una lista de landmarks 2D alrededor de origin."""
    ox, oy = origin
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rotated = []
    for x, y, z in pts:
        dx, dy = x - ox, y - oy
        rotated.append((ox + dx * c - dy * s, oy + dx * s + dy * c, z))
    return rotated


def _make_hand_landmarks(gesture: Gesture, tilt_rad: float = 0.0) -> list[tuple[float, float, float]]:
    """Genera 21 landmarks normalizados realistas para cada gesto."""
    # Base: palma centrada en (0.5, 0.55) con palm_size = 0.16 (muñeca 0.66 -> mcp9 0.50)
    lm: list[tuple[float, float, float]] = [(0.50, 0.50, 0.0)] * 21
    lm[0] = (0.50, 0.66, 0.0)   # WRIST
    lm[1] = (0.45, 0.62, 0.0)   # THUMB_CMC
    lm[2] = (0.42, 0.57, 0.0)   # THUMB_MCP
    lm[5] = (0.44, 0.51, 0.0)   # INDEX_MCP
    lm[9] = (0.50, 0.50, 0.0)   # MIDDLE_MCP
    lm[13] = (0.55, 0.51, 0.0)  # RING_MCP
    lm[17] = (0.60, 0.53, 0.0)  # PINKY_MCP

    def set_finger(mcp: int, pip: int, tip: int, x: float, extended: bool) -> None:
        base_y = lm[mcp][1]
        if extended:
            lm[pip] = (x, base_y - 0.08, 0.0)
            lm[tip] = (x, base_y - 0.16, 0.0)
        else:
            lm[pip] = (x, base_y - 0.03, 0.0)
            lm[tip] = (x, base_y + 0.04, 0.0)

    if gesture == Gesture.OPEN_PALM:
        lm[3] = (0.37, 0.52, 0.0)
        lm[4] = (0.33, 0.47, 0.0)
        set_finger(5, 6, 8, 0.44, True)
        set_finger(9, 10, 12, 0.50, True)
        set_finger(13, 14, 16, 0.55, True)
        set_finger(17, 18, 20, 0.60, True)
    elif gesture == Gesture.PINCH:
        lm[3] = (0.41, 0.49, 0.0)
        lm[4] = (0.43, 0.42, 0.0)
        lm[6] = (0.44, 0.45, 0.0)
        lm[8] = (0.44, 0.41, 0.0)  # Punta índice tocando pulgar (dist ~0.014 < 0.34 * 0.16)
        set_finger(9, 10, 12, 0.50, True)
        set_finger(13, 14, 16, 0.55, True)
        set_finger(17, 18, 20, 0.60, True)
    elif gesture == Gesture.FIST:
        lm[3] = (0.45, 0.54, 0.0)
        lm[4] = (0.49, 0.53, 0.0)
        set_finger(5, 6, 8, 0.44, False)
        set_finger(9, 10, 12, 0.50, False)
        set_finger(13, 14, 16, 0.55, False)
        set_finger(17, 18, 20, 0.60, False)
    elif gesture == Gesture.PEACE:
        lm[3] = (0.45, 0.55, 0.0)
        lm[4] = (0.49, 0.54, 0.0)
        set_finger(5, 6, 8, 0.43, True)
        set_finger(9, 10, 12, 0.51, True)
        set_finger(13, 14, 16, 0.55, False)
        set_finger(17, 18, 20, 0.60, False)
    elif gesture == Gesture.THUMBS_UP:
        lm[2] = (0.44, 0.52, 0.0)
        lm[3] = (0.42, 0.44, 0.0)
        lm[4] = (0.41, 0.36, 0.0)
        set_finger(5, 6, 8, 0.45, False)
        set_finger(9, 10, 12, 0.50, False)
        set_finger(13, 14, 16, 0.55, False)
        set_finger(17, 18, 20, 0.60, False)

    if abs(tilt_rad) > 1e-6:
        return _rotate_landmarks(lm, tilt_rad, origin=(0.50, 0.55))
    return lm


class TestGestureRecognizer(unittest.TestCase):
    def test_all_five_gestures_classified(self) -> None:
        for gesture in (
            Gesture.OPEN_PALM,
            Gesture.PINCH,
            Gesture.FIST,
            Gesture.PEACE,
            Gesture.THUMBS_UP,
        ):
            lms = _make_hand_landmarks(gesture)
            self.assertEqual(classify_gesture(lms), gesture, f"Fallo al clasificar {gesture}")

    def test_rotation_invariance_open_palm_and_peace(self) -> None:
        for angle in (-0.65, 0.70):
            self.assertEqual(classify_gesture(_make_hand_landmarks(Gesture.OPEN_PALM, angle)), Gesture.OPEN_PALM)
            self.assertEqual(classify_gesture(_make_hand_landmarks(Gesture.PEACE, angle)), Gesture.PEACE)

    def test_orientation_and_continuous_unwrapping(self) -> None:
        upright = _make_hand_landmarks(Gesture.OPEN_PALM, tilt_rad=0.0)
        self.assertAlmostEqual(compute_hand_orientation(upright), 0.0, places=2)

        tilted = _make_hand_landmarks(Gesture.OPEN_PALM, tilt_rad=0.55)
        self.assertAlmostEqual(compute_hand_orientation(tilted), 0.55, places=2)

        # Cruce de +-pi sin saltos bruscos
        unwrapped = unwrap_angle(math.pi - 0.1, -math.pi + 0.1)
        self.assertAlmostEqual(unwrapped, math.pi + 0.1, places=4)

        smoother = HandSmoother()
        center = compute_palm_center(upright, 1280, 720)
        s1 = smoother.update(0, "Right", center, math.pi - 0.08, Gesture.OPEN_PALM, 1 / 60)
        s2 = smoother.update(0, "Right", center, -math.pi + 0.08, Gesture.OPEN_PALM, 1 / 60)
        self.assertGreater(s2.angle, s1.angle)


class TestPhysicsAndCollisions(unittest.TestCase):
    def _hand(self, x: float, y: float, angle: float, gesture: Gesture = Gesture.OPEN_PALM) -> HandState:
        return HandState(
            hand_id=0,
            handedness="Right",
            position=(x, y),
            angle=angle,
            raw_angle=angle,
            velocity=(0.0, 0.0),
            gesture=gesture,
            pinch_point=(x, y),
        )

    def test_dynamic_paddle_tracks_position_and_orientation(self) -> None:
        world = PhysicsWorld()
        world.clear_level_entities()
        ctrl = world.hand_controllers[0]
        self.assertEqual(ctrl.body.body_type, pymunk.Body.DYNAMIC)

        # Primer paso: fija posición inicial y gira a +0.8 rad
        for _ in range(45):
            world.step(1 / 60, [self._hand(640.0, 480.0, 0.8)])
        self.assertAlmostEqual(float(ctrl.body.position.x), 640.0, delta=6.0)
        self.assertAlmostEqual(float(ctrl.body.position.y), 480.0, delta=6.0)
        self.assertAlmostEqual(float(ctrl.body.angle), 0.8, delta=0.08)

        # Segundo paso: desplaza a (860, 390) y rota a -0.7 rad
        for _ in range(55):
            world.step(1 / 60, [self._hand(860.0, 390.0, -0.7)])
        self.assertAlmostEqual(float(ctrl.body.position.x), 860.0, delta=10.0)
        self.assertAlmostEqual(float(ctrl.body.position.y), 390.0, delta=10.0)
        self.assertAlmostEqual(float(ctrl.body.angle), -0.7, delta=0.10)

    def test_pinch_grabs_moves_and_throws_orb(self) -> None:
        world = PhysicsWorld()
        world.clear_level_entities()
        world.set_gravity_preset(2)  # Gravedad cero para prueba limpia de agarre
        orb = world.spawn_orb((400.0, 400.0), velocity=(0.0, 0.0))

        # Activar PINCH sobre el orbe
        events = world.step(1 / 60, [self._hand(400.0, 400.0, 0.0, Gesture.PINCH)])
        self.assertTrue(any(ev.kind == "grab" for ev in events))
        self.assertIsNotNone(world.hand_controllers[0].grab_joint)

        # Arrastrar hacia la derecha rápidamente
        for i in range(1, 20):
            world.step(1 / 60, [self._hand(400.0 + i * 14.0, 380.0, 0.0, Gesture.PINCH)])
        self.assertGreater(float(orb.body.position.x), 560.0)

        # Soltar cambiando a OPEN_PALM y comprobar que conserva velocidad hacia +x
        world.step(1 / 60, [self._hand(680.0, 380.0, 0.0, Gesture.OPEN_PALM)])
        self.assertIsNone(world.hand_controllers[0].grab_joint)
        self.assertGreater(float(orb.body.velocity.x), 120.0)

    def test_collision_goal_sensor_scores_and_removes_orb(self) -> None:
        world = PhysicsWorld()
        world.clear_level_entities()
        world.auto_dispenser = False
        world.spawn_goal((500.0, 300.0), radius=40.0)
        orb = world.spawn_orb((440.0, 300.0), velocity=(400.0, 0.0))

        seen_goal = False
        for _ in range(30):
            events = world.step(1 / 60, [])
            if any(ev.kind == "goal" for ev in events):
                seen_goal = True
        self.assertTrue(seen_goal)
        self.assertGreaterEqual(world.score, 200)
        self.assertEqual(world.goals_scored, 1)
        self.assertNotIn(orb, world.orbs)

    def test_collision_block_shatter_creates_debris(self) -> None:
        world = PhysicsWorld()
        world.clear_level_entities()
        world.set_gravity_preset(2)
        world.auto_dispenser = False
        blk = world.spawn_block((520.0, 300.0), width=60.0, height=30.0, hp=1)
        world.spawn_orb((420.0, 300.0), velocity=(650.0, 0.0))

        shattered = False
        for _ in range(30):
            events = world.step(1 / 60, [])
            if any(ev.kind == "shatter" for ev in events):
                shattered = True
        self.assertTrue(shattered)
        self.assertNotIn(blk, world.blocks)
        self.assertGreater(len(world.debris), 0)

    def test_collision_bumper_portal_hazard_and_paddle_bounce(self) -> None:
        world = PhysicsWorld()
        world.clear_level_entities()
        world.set_gravity_preset(2)
        world.auto_dispenser = False

        # Bumper
        world.spawn_bumper((500.0, 300.0), radius=28.0)
        orb_b = world.spawn_orb((440.0, 300.0), velocity=(220.0, 0.0))
        bumped = False
        for _ in range(30):
            if any(ev.kind == "bumper" for ev in world.step(1 / 60, [])):
                bumped = True
        self.assertTrue(bumped)
        self.assertGreater(float(orb_b.body.velocity.length), 500.0)
        world.remove_orb_safe(orb_b)

        # Portales A -> B
        _, portal_b = world.spawn_portal_pair((300.0, 300.0), (920.0, 220.0), radius=34.0)
        orb_p = world.spawn_orb((240.0, 300.0), velocity=(380.0, 0.0))
        teleported = False
        dist_at_teleport = 9999.0
        for _ in range(30):
            if any(ev.kind == "portal" for ev in world.step(1 / 60, [])):
                teleported = True
                dist_at_teleport = math.hypot(
                    float(orb_p.body.position.x) - float(portal_b.body.position.x),
                    float(orb_p.body.position.y) - float(portal_b.body.position.y),
                )
                break
        self.assertTrue(teleported)
        self.assertLess(dist_at_teleport, 90.0)
        world.remove_orb_safe(orb_p)

        # Hazard
        world.score = 300
        world.combo = 4
        world.spawn_hazard((500.0, 520.0), width=140.0, height=24.0)
        world.spawn_orb((500.0, 470.0), velocity=(0.0, 320.0))
        hit_hazard = False
        for _ in range(30):
            if any(ev.kind == "hazard" for ev in world.step(1 / 60, [])):
                hit_hazard = True
        self.assertTrue(hit_hazard)
        self.assertEqual(world.combo, 1)
        self.assertEqual(world.score, 250)

        # Rebote Pala <-> Orbe
        world.spawn_orb((700.0, 340.0), velocity=(0.0, 320.0))
        bounced = False
        for _ in range(35):
            events = world.step(1 / 60, [self._hand(700.0, 420.0, 0.15, Gesture.OPEN_PALM)])
            if any(ev.kind == "bounce" for ev in events):
                bounced = True
        self.assertTrue(bounced)

    def test_peace_and_thumbs_up_gestures_and_levels(self) -> None:
        world = PhysicsWorld()
        world.clear_level_entities()
        world.auto_dispenser = False

        events = world.step(1 / 60, [self._hand(640.0, 420.0, 0.2, Gesture.PEACE)])
        self.assertTrue(any(ev.kind == "spawn" for ev in events))
        self.assertEqual(len(world.orbs), 1)

        prev_grav = world.gravity_index
        events = world.step(1 / 60, [self._hand(640.0, 420.0, 0.0, Gesture.THUMBS_UP)])
        self.assertTrue(any(ev.kind == "gravity" for ev in events))
        self.assertNotEqual(world.gravity_index, prev_grav)

        # Carga y simula 120 pasos en los 3 niveles de campaña y Sandbox
        for lvl in range(3):
            load_level(world, lvl, reset_score=True)
            for _ in range(120):
                world.step(1 / 60, [self._hand(640.0, 500.0, 0.1)])
        load_sandbox(world)
        for _ in range(120):
            world.step(1 / 60, [self._hand(640.0, 500.0, -0.1)])


class TestHeadlessGameSmoke(unittest.TestCase):
    def test_headless_game_renders_20_frames(self) -> None:
        game = Game(no_camera=True, mode="campaign", level=1, audio_enabled=False)
        try:
            game.debug_draw = True
            for i in range(20):
                hand = HandState(
                    hand_id=0,
                    handedness="Right",
                    position=(540.0 + i * 5.0, 480.0),
                    angle=0.12 * math.sin(i * 0.2),
                    raw_angle=0.0,
                    velocity=(100.0, 0.0),
                    gesture=Gesture.OPEN_PALM if i < 10 else Gesture.FIST,
                )
                game.step_once(1 / 60, simulated_hands=[hand])
            self.assertTrue(game.running)
        finally:
            game.close()


if __name__ == "__main__":
    unittest.main()
