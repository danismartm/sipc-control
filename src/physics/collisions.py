"""Sistema de manejadores de colisión de Pymunk (compatible con Pymunk 6 y 7)."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Callable, Optional

import pymunk

from src.config import (
    BUMPER_COLOR,
    CollisionEvent,
    CollisionType,
    GOAL_COLOR,
    HAZARD_COLOR,
    ORB_CORE,
    PORTAL_A_COLOR,
    PORTAL_B_COLOR,
)

if TYPE_CHECKING:
    from src.physics.world import PhysicsWorld


def register_collision(
    space: pymunk.Space,
    col_a: int,
    col_b: int,
    begin: Optional[Callable[[pymunk.Arbiter, pymunk.Space, object], Optional[bool]]] = None,
    pre_solve: Optional[Callable[[pymunk.Arbiter, pymunk.Space, object], Optional[bool]]] = None,
    post_solve: Optional[Callable[[pymunk.Arbiter, pymunk.Space, object], None]] = None,
    separate: Optional[Callable[[pymunk.Arbiter, pymunk.Space, object], None]] = None,
) -> None:
    """Registra callbacks de colisión de forma compatible con Pymunk 7+ y Pymunk 6.x."""
    if hasattr(space, "on_collision"):
        def _wrap_bool(fn):
            if fn is None:
                return None

            def _wrapped(arbiter: pymunk.Arbiter, sp: pymunk.Space, data: object) -> None:
                result = fn(arbiter, sp, data)
                if result is False:
                    arbiter.process_collision = False

            return _wrapped

        space.on_collision(
            col_a,
            col_b,
            begin=_wrap_bool(begin),
            pre_solve=_wrap_bool(pre_solve),
            post_solve=post_solve,
            separate=separate,
        )
    else:  # pragma: no cover - compatibilidad con Pymunk 6.x
        handler = space.add_collision_handler(col_a, col_b)
        if begin is not None:
            handler.begin = begin
        if pre_solve is not None:
            handler.pre_solve = pre_solve
        if post_solve is not None:
            handler.post_solve = post_solve
        if separate is not None:
            handler.separate = separate


class CollisionSystem:
    """Conecta todos los eventos de colisión entre entidades de PhysicsWorld."""

    def __init__(self, world: PhysicsWorld) -> None:
        self.world = world
        self._register_all()

    def _register_all(self) -> None:
        space = self.world.space

        # 1. Orbe -> Sensor de Meta
        register_collision(
            space,
            CollisionType.ENERGY_ORB,
            CollisionType.GOAL_SENSOR,
            begin=self._on_orb_goal_begin,
            separate=self._on_orb_goal_separate,
        )

        # 2. Orbe -> Bloque destructible
        register_collision(
            space,
            CollisionType.ENERGY_ORB,
            CollisionType.TARGET_BLOCK,
            post_solve=self._on_orb_block_post_solve,
        )

        # 3. Pala dinámica (Mano) -> Bloque destructible
        register_collision(
            space,
            CollisionType.HAND_PADDLE,
            CollisionType.TARGET_BLOCK,
            post_solve=self._on_paddle_block_post_solve,
        )

        # 4. Pala dinámica (Mano) -> Orbe
        register_collision(
            space,
            CollisionType.HAND_PADDLE,
            CollisionType.ENERGY_ORB,
            post_solve=self._on_paddle_orb_post_solve,
            separate=self._on_paddle_orb_separate,
        )

        # 5. Orbe -> Bumper elástico
        register_collision(
            space,
            CollisionType.ENERGY_ORB,
            CollisionType.BUMPER,
            post_solve=self._on_orb_bumper_post_solve,
        )

        # 6. Orbe -> Portales A y B
        register_collision(
            space,
            CollisionType.ENERGY_ORB,
            CollisionType.PORTAL_A,
            begin=self._on_orb_portal_begin,
            separate=self._on_orb_portal_separate,
        )
        register_collision(
            space,
            CollisionType.ENERGY_ORB,
            CollisionType.PORTAL_B,
            begin=self._on_orb_portal_begin,
            separate=self._on_orb_portal_separate,
        )

        # 7. Orbe -> Zona de peligro (Hazard)
        register_collision(
            space,
            CollisionType.ENERGY_ORB,
            CollisionType.HAZARD,
            begin=self._on_orb_hazard_begin,
        )

        # 8. Pala (Mano) -> Zona de peligro
        register_collision(
            space,
            CollisionType.HAND_PADDLE,
            CollisionType.HAZARD,
            begin=self._on_paddle_hazard_begin,
        )

    @staticmethod
    def _contact_point(arbiter: pymunk.Arbiter, fallback: tuple[float, float]) -> tuple[float, float]:
        if arbiter.contact_point_set.points:
            pt = arbiter.contact_point_set.points[0].point_a
            return (float(pt.x), float(pt.y))
        return fallback

    def _on_orb_goal_begin(self, arbiter: pymunk.Arbiter, space: pymunk.Space, _data: object) -> bool:
        orb_shape, goal_shape = arbiter.shapes
        orb = self.world.find_orb(orb_shape)
        goal = self.world.find_goal(goal_shape)
        if orb is None or goal is None or orb.scored:
            return False

        orb.scored = True
        self.world.combo = min(10, self.world.combo + 1)
        points = (200 if orb.is_golden else 100) * self.world.combo
        self.world.score += points
        self.world.goals_scored += 1
        goal.pulse_timer = 0.6

        pos = (float(goal.body.position.x), float(goal.body.position.y))
        self.world.events.append(
            CollisionEvent(
                kind="goal",
                position=pos,
                impulse=float(orb.body.velocity.length),
                color=GOAL_COLOR,
                text=f"+{points} META x{self.world.combo}",
            )
        )

        def _remove_orb(sp: pymunk.Space, key: object, data: object = None) -> None:
            self.world.remove_orb_safe(orb)

        space.add_post_step_callback(_remove_orb, ("goal_orb", id(orb)))
        return False

    def _on_orb_goal_separate(self, _arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        return None

    def _on_orb_block_post_solve(self, arbiter: pymunk.Arbiter, space: pymunk.Space, _data: object) -> None:
        orb_shape, block_shape = arbiter.shapes
        block = self.world.find_block(block_shape)
        if block is None or block.destroyed:
            return

        impulse = float(arbiter.total_impulse.length)
        if impulse < 85.0:
            return

        contact = self._contact_point(arbiter, (float(block.body.position.x), float(block.body.position.y)))
        damage = 2 if impulse > 420.0 else 1
        self._damage_block(space, block, damage, impulse, contact)

    def _on_paddle_block_post_solve(self, arbiter: pymunk.Arbiter, space: pymunk.Space, _data: object) -> None:
        paddle_shape, block_shape = arbiter.shapes
        block = self.world.find_block(block_shape)
        ctrl = self.world.find_hand_controller(paddle_shape)
        if block is None or block.destroyed or ctrl is None:
            return

        impulse = float(arbiter.total_impulse.length)
        threshold = 220.0 if ctrl.is_fist else 480.0
        if impulse < threshold:
            return

        contact = self._contact_point(arbiter, (float(block.body.position.x), float(block.body.position.y)))
        damage = 2 if ctrl.is_fist else 1
        self._damage_block(space, block, damage, impulse, contact)

    def _damage_block(
        self,
        space: pymunk.Space,
        block: object,
        damage: int,
        impulse: float,
        contact: tuple[float, float],
    ) -> None:
        from src.physics.world import BlockEntity

        assert isinstance(block, BlockEntity)
        block.hp -= damage
        block.hit_flash = 0.20

        if block.hp <= 0 and not block.destroyed:
            block.destroyed = True
            self.world.combo = min(10, self.world.combo + 1)
            points = 60 * block.max_hp * self.world.combo
            self.world.score += points
            self.world.blocks_broken += 1

            self.world.events.append(
                CollisionEvent(
                    kind="shatter",
                    position=contact,
                    impulse=impulse,
                    color=block.base_color,
                    text=f"+{points}",
                )
            )

            def _shatter(sp: pymunk.Space, key: object, data: object = None) -> None:
                self.world.shatter_block_safe(block)

            space.add_post_step_callback(_shatter, ("shatter", id(block)))
        else:
            self.world.events.append(
                CollisionEvent(
                    kind="hit",
                    position=contact,
                    impulse=impulse,
                    color=block.base_color,
                )
            )

    def _on_paddle_orb_post_solve(self, arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        paddle_shape, orb_shape = arbiter.shapes
        ctrl = self.world.find_hand_controller(paddle_shape)
        orb = self.world.find_orb(orb_shape)
        if ctrl is None or orb is None:
            return

        impulse = float(arbiter.total_impulse.length)
        contact = self._contact_point(arbiter, (float(orb.body.position.x), float(orb.body.position.y)))

        # En modo Puño aplicamos un impulso extra amplificado en la dirección del golpe
        if ctrl.is_fist and impulse > 40.0:
            normal = arbiter.normal
            boost = normal * 180.0
            orb.body.apply_impulse_at_local_point((boost.x, boost.y), (0, 0))

        if impulse > 60.0:
            self.world.events.append(
                CollisionEvent(
                    kind="bounce",
                    position=contact,
                    impulse=impulse,
                    color=ctrl.accent_color,
                )
            )

    def _on_paddle_orb_separate(self, _arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        return None

    def _on_orb_bumper_post_solve(self, arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        orb_shape, bumper_shape = arbiter.shapes
        orb = self.world.find_orb(orb_shape)
        bumper = self.world.find_bumper(bumper_shape)
        if orb is None or bumper is None:
            return

        delta = orb.body.position - bumper.body.position
        direction = delta.normalized() if delta.length > 1e-4 else pymunk.Vec2d(0.0, -1.0)
        orb.body.velocity = direction * max(560.0, float(orb.body.velocity.length) * 1.12)
        bumper.flash_timer = 0.25

        self.world.score += 35 * max(1, self.world.combo)
        pos = self._contact_point(arbiter, (float(bumper.body.position.x), float(bumper.body.position.y)))
        self.world.events.append(
            CollisionEvent(
                kind="bumper",
                position=pos,
                impulse=float(arbiter.total_impulse.length),
                color=BUMPER_COLOR,
                text=f"+{35 * max(1, self.world.combo)}",
            )
        )

    def _on_orb_portal_begin(self, arbiter: pymunk.Arbiter, space: pymunk.Space, _data: object) -> bool:
        orb_shape, portal_shape = arbiter.shapes
        orb = self.world.find_orb(orb_shape)
        portal = self.world.find_portal(portal_shape)
        if orb is None or portal is None or portal.partner is None:
            return False

        now = self.world.sim_time
        if now - orb.last_portal_time < 0.50:
            return False

        orb.last_portal_time = now
        dest = portal.partner
        dest_pos = (float(dest.body.position.x), float(dest.body.position.y))
        portal_color = PORTAL_A_COLOR if portal.pair_kind == CollisionType.PORTAL_A else PORTAL_B_COLOR

        def _teleport(sp: pymunk.Space, key: object, data: object = None) -> None:
            if orb.shape not in sp.shapes:
                return
            speed = max(280.0, float(orb.body.velocity.length))
            vx = math.cos(dest.exit_angle) * speed
            vy = math.sin(dest.exit_angle) * speed
            offset_x = math.cos(dest.exit_angle) * (dest.radius + orb.radius + 6.0)
            offset_y = math.sin(dest.exit_angle) * (dest.radius + orb.radius + 6.0)
            orb.body.position = (dest_pos[0] + offset_x, dest_pos[1] + offset_y)
            orb.body.velocity = (vx, vy)
            orb.trail.clear()
            dest.pulse_timer = 0.45
            portal.pulse_timer = 0.45

        space.add_post_step_callback(_teleport, ("teleport", id(orb)))

        self.world.events.append(
            CollisionEvent(
                kind="portal",
                position=(float(portal.body.position.x), float(portal.body.position.y)),
                color=portal_color,
                text="TELETRANSPORTE",
                extra={"dest": dest_pos},
            )
        )
        return False

    def _on_orb_portal_separate(self, _arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        return None

    def _on_orb_hazard_begin(self, arbiter: pymunk.Arbiter, space: pymunk.Space, _data: object) -> bool:
        orb_shape, hazard_shape = arbiter.shapes
        orb = self.world.find_orb(orb_shape)
        if orb is None or orb.scored:
            return False

        orb.scored = True
        self.world.combo = 1
        self.world.score = max(0, self.world.score - 50)
        pos = (float(orb.body.position.x), float(orb.body.position.y))
        self.world.events.append(
            CollisionEvent(
                kind="hazard",
                position=pos,
                color=HAZARD_COLOR,
                text="-50 PELIGRO",
            )
        )

        def _destroy_orb(sp: pymunk.Space, key: object, data: object = None) -> None:
            self.world.remove_orb_safe(orb)

        space.add_post_step_callback(_destroy_orb, ("hazard_orb", id(orb)))
        return False

    def _on_paddle_hazard_begin(self, arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> bool:
        paddle_shape, hazard_shape = arbiter.shapes
        ctrl = self.world.find_hand_controller(paddle_shape)
        if ctrl is not None:
            pos = self._contact_point(arbiter, (float(ctrl.body.position.x), float(ctrl.body.position.y)))
            self.world.events.append(
                CollisionEvent(
                    kind="warning",
                    position=pos,
                    color=HAZARD_COLOR,
                )
            )
        return True
