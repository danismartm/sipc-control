"""Renderizador Pygame 2D con efectos de partículas, modo AR, PiP y Debug Pymunk."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util

from src.config import (
    BG_DARK,
    BG_GRID,
    BUMPER_COLOR,
    CollisionEvent,
    CollisionType,
    GOAL_COLOR,
    Gesture,
    HAZARD_COLOR,
    HEIGHT,
    HUD_BG,
    HUD_BORDER,
    HUD_HEIGHT,
    PINCH_PURPLE,
    PLAYFIELD_BOTTOM,
    PLAYFIELD_LEFT,
    PLAYFIELD_RIGHT,
    PLAYFIELD_TOP,
    PORTAL_A_COLOR,
    PORTAL_B_COLOR,
    TEXT_ACCENT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    WALL_COLOR,
    WALL_THICKNESS,
    WIDTH,
)
from src.physics.world import DynamicHandController, PhysicsWorld


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    color: tuple[int, int, int]
    ttl: float
    max_ttl: float


@dataclass
class FloatingText:
    x: float
    y: float
    text: str
    color: tuple[int, int, int]
    ttl: float
    max_ttl: float


class Renderer:
    """Dibuja la simulación Pymunk, telemetría HUD, modo AR y vista PiP de cámara."""

    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width = width
        self.height = height
        self._rng = random.Random(7)

        self.font_title = pygame.font.SysFont("Menlo,Monaco,DejaVu Sans,Arial", 20, bold=True)
        self.font_hud = pygame.font.SysFont("Menlo,Monaco,DejaVu Sans,Arial", 16, bold=True)
        self.font_small = pygame.font.SysFont("Menlo,Monaco,DejaVu Sans,Arial", 13)
        self.font_popup = pygame.font.SysFont("Menlo,Monaco,DejaVu Sans,Arial", 16, bold=True)
        self.font_banner = pygame.font.SysFont("Menlo,Monaco,DejaVu Sans,Arial", 30, bold=True)

        self.particles: list[Particle] = []
        self.popups: list[FloatingText] = []
        self._motes = [
            [self._rng.uniform(PLAYFIELD_LEFT, PLAYFIELD_RIGHT), self._rng.uniform(PLAYFIELD_TOP, PLAYFIELD_BOTTOM), self._rng.uniform(1.0, 2.4)]
            for _ in range(38)
        ]

    def ingest_events(self, events: list[CollisionEvent]) -> None:
        """Convierte los eventos de colisión en partículas y textos flotantes."""
        for ev in events:
            count = 18 if ev.kind in ("goal", "shatter", "hazard", "level_up") else 7
            speed_scale = 260.0 if ev.kind in ("goal", "shatter", "hazard") else 140.0
            for _ in range(count):
                ang = self._rng.uniform(0.0, 2.0 * math.pi)
                spd = self._rng.uniform(45.0, speed_scale)
                ttl = self._rng.uniform(0.28, 0.65)
                self.particles.append(
                    Particle(
                        x=ev.position[0],
                        y=ev.position[1],
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        radius=self._rng.uniform(2.2, 5.2),
                        color=ev.color,
                        ttl=ttl,
                        max_ttl=ttl,
                    )
                )
            if ev.text:
                self.popups.append(
                    FloatingText(
                        x=ev.position[0],
                        y=ev.position[1] - 12.0,
                        text=ev.text,
                        color=ev.color,
                        ttl=1.05,
                        max_ttl=1.05,
                    )
                )

    def update_effects(self, dt: float, gravity: tuple[float, float]) -> None:
        """Actualiza partículas, textos flotantes y motas ambientales."""
        gx, gy = gravity
        for m in self._motes:
            m[0] = (m[0] + gx * 0.03 * dt) % self.width
            m[1] += (gy * 0.04 + 12.0) * dt
            if m[1] > PLAYFIELD_BOTTOM:
                m[1] = PLAYFIELD_TOP + 2.0
            elif m[1] < PLAYFIELD_TOP:
                m[1] = PLAYFIELD_BOTTOM - 2.0

        for p in list(self.particles):
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.94
            p.vy *= 0.94
            p.ttl -= dt
            if p.ttl <= 0.0:
                self.particles.remove(p)

        for pop in list(self.popups):
            pop.y -= 36.0 * dt
            pop.ttl -= dt
            if pop.ttl <= 0.0:
                self.popups.remove(pop)

    @staticmethod
    def _rgb_to_surface(frame_rgb: np.ndarray, size: tuple[int, int]) -> pygame.Surface:
        resized = cv2.resize(frame_rgb, size, interpolation=cv2.INTER_LINEAR)
        # pygame.surfarray espera ejes (W, H, C)
        return pygame.surfarray.make_surface(np.transpose(resized, (1, 0, 2)))

    def draw(
        self,
        surface: pygame.Surface,
        world: PhysicsWorld,
        frame_rgb: Optional[np.ndarray],
        annotated_rgb: Optional[np.ndarray],
        *,
        ar_mode: bool,
        show_pip: bool,
        debug_draw: bool,
        show_help: bool,
        input_label: str,
        fps: float,
        camera_status: str,
        muted: bool,
    ) -> None:
        """Dibuja un fotograma completo sobre la superficie Pygame."""
        surface.fill(BG_DARK)

        # Fondo AR opcional con la cámara semitransparente detrás de la simulación física
        if ar_mode and frame_rgb is not None:
            ar_surf = self._rgb_to_surface(frame_rgb, (self.width, self.height))
            ar_surf.set_alpha(96)
            surface.blit(ar_surf, (0, 0))

        self._draw_grid_and_motes(surface, ar_mode)
        self._draw_walls(surface)
        self._draw_goals(surface, world)
        self._draw_portals(surface, world)
        self._draw_hazards(surface, world)
        self._draw_bumpers(surface, world)
        self._draw_blocks(surface, world)
        self._draw_debris(surface, world)
        self._draw_orbs(surface, world)
        self._draw_hands(surface, world)
        self._draw_effects(surface)

        if debug_draw:
            pymunk.pygame_util.positive_y_is_up = False
            options = pymunk.pygame_util.DrawOptions(surface)
            world.space.debug_draw(options)

        if show_pip:
            self._draw_pip(surface, annotated_rgb, camera_status)

        self._draw_hud(surface, world, input_label, fps, ar_mode, debug_draw, muted)

        if world.level_completed and world.mode == "campaign":
            self._draw_level_complete_banner(surface, world)

        if show_help:
            self._draw_help_overlay(surface)

    def _draw_grid_and_motes(self, surface: pygame.Surface, ar_mode: bool) -> None:
        if not ar_mode:
            step = 48
            for x in range(PLAYFIELD_LEFT, PLAYFIELD_RIGHT, step):
                pygame.draw.line(surface, BG_GRID, (x, PLAYFIELD_TOP), (x, PLAYFIELD_BOTTOM), 1)
            for y in range(PLAYFIELD_TOP, PLAYFIELD_BOTTOM, step):
                pygame.draw.line(surface, BG_GRID, (PLAYFIELD_LEFT, y), (PLAYFIELD_RIGHT, y), 1)
        for mx, my, mr in self._motes:
            pygame.draw.circle(surface, (48, 62, 102), (int(mx), int(my)), int(mr))

    def _draw_walls(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(
            surface,
            WALL_COLOR,
            pygame.Rect(
                PLAYFIELD_LEFT - WALL_THICKNESS // 2,
                PLAYFIELD_TOP - WALL_THICKNESS // 2,
                (PLAYFIELD_RIGHT - PLAYFIELD_LEFT) + WALL_THICKNESS,
                (PLAYFIELD_BOTTOM - PLAYFIELD_TOP) + WALL_THICKNESS,
            ),
            width=4,
            border_radius=8,
        )

    def _draw_goals(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        t = world.sim_time
        for goal in world.goals:
            gx, gy = int(goal.body.position.x), int(goal.body.position.y)
            pulse = 1.0 + 0.14 * math.sin(t * 4.5) + goal.pulse_timer * 0.35
            r = int(goal.radius * pulse)
            pygame.draw.circle(surface, (18, 68, 54), (gx, gy), r)
            pygame.draw.circle(surface, GOAL_COLOR, (gx, gy), r, width=3)
            pygame.draw.circle(surface, (167, 243, 208), (gx, gy), max(8, int(r * 0.48)), width=2)
            lbl = self.font_small.render("META", True, (220, 252, 231))
            surface.blit(lbl, lbl.get_rect(center=(gx, gy)))

    def _draw_portals(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        t = world.sim_time
        for portal in world.portals:
            px, py = int(portal.body.position.x), int(portal.body.position.y)
            color = PORTAL_A_COLOR if portal.pair_kind == CollisionType.PORTAL_A else PORTAL_B_COLOR
            r = int(portal.radius * (1.0 + portal.pulse_timer * 0.25))
            pygame.draw.circle(surface, (28, 22, 48), (px, py), r)
            pygame.draw.circle(surface, color, (px, py), r, width=3)
            # Dos arcos giratorios para dar sensación de vórtice
            rect = pygame.Rect(px - r + 5, py - r + 5, (r - 5) * 2, (r - 5) * 2)
            a0 = (t * 3.2) % (2.0 * math.pi)
            pygame.draw.arc(surface, (255, 255, 255), rect, a0, a0 + 1.8, 2)
            pygame.draw.arc(surface, color, rect, a0 + math.pi, a0 + math.pi + 1.8, 2)
            tag = "P-A" if portal.pair_kind == CollisionType.PORTAL_A else "P-B"
            lbl = self.font_small.render(tag, True, TEXT_PRIMARY)
            surface.blit(lbl, lbl.get_rect(center=(px, py)))

    def _draw_hazards(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        for haz in world.hazards:
            hx, hy = int(haz.body.position.x), int(haz.body.position.y)
            rect = pygame.Rect(hx - int(haz.width // 2), hy - int(haz.height // 2), int(haz.width), int(haz.height))
            pygame.draw.rect(surface, (74, 20, 24), rect, border_radius=5)
            pygame.draw.rect(surface, HAZARD_COLOR, rect, width=2, border_radius=5)
            lbl = self.font_small.render("PELIGRO", True, (254, 202, 202))
            surface.blit(lbl, lbl.get_rect(center=rect.center))

    def _draw_bumpers(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        for bmp in world.bumpers:
            bx, by = int(bmp.body.position.x), int(bmp.body.position.y)
            r = int(bmp.radius * (1.0 + bmp.flash_timer * 0.45))
            fill = (255, 237, 213) if bmp.flash_timer > 0.05 else (76, 38, 16)
            pygame.draw.circle(surface, fill, (bx, by), r)
            pygame.draw.circle(surface, BUMPER_COLOR, (bx, by), r, width=4)
            pygame.draw.circle(surface, (255, 247, 237), (bx, by), max(5, r // 3), width=2)

    def _draw_blocks(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        for blk in world.blocks:
            pts = [blk.body.local_to_world(v) for v in blk.shape.get_vertices()]
            poly_pts = [(int(p.x), int(p.y)) for p in pts]
            color = (255, 255, 255) if blk.hit_flash > 0.02 else blk.base_color
            fill = tuple(max(18, c // 3) for c in color)
            pygame.draw.polygon(surface, fill, poly_pts)
            pygame.draw.polygon(surface, color, poly_pts, width=3)

            if blk.hp < blk.max_hp:
                cx, cy = int(blk.body.position.x), int(blk.body.position.y)
                pygame.draw.line(surface, (255, 255, 255), (cx - 10, cy - 6), (cx + 4, cy + 5), 2)
                pygame.draw.line(surface, (255, 255, 255), (cx + 4, cy + 5), (cx + 12, cy - 3), 2)

    def _draw_debris(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        for deb in world.debris:
            pts = [deb.body.local_to_world(v) for v in deb.shape.get_vertices()]
            poly_pts = [(int(p.x), int(p.y)) for p in pts]
            fade = max(0.2, deb.ttl / max(0.01, deb.max_ttl))
            col = tuple(int(c * fade) for c in deb.color)
            pygame.draw.polygon(surface, col, poly_pts)

    def _draw_orbs(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        for orb in world.orbs:
            # Estela de trayectoria
            n = len(orb.trail)
            for idx, (tx, ty) in enumerate(orb.trail):
                ratio = (idx + 1) / max(1, n)
                r = max(2, int(orb.radius * 0.55 * ratio))
                col = tuple(int(c * ratio * 0.45) for c in orb.color)
                pygame.draw.circle(surface, col, (int(tx), int(ty)), r)

            ox, oy = int(orb.body.position.x), int(orb.body.position.y)
            r = int(orb.radius)
            pygame.draw.circle(surface, tuple(c // 3 for c in orb.color), (ox, oy), r + 4)
            pygame.draw.circle(surface, orb.color, (ox, oy), r)
            pygame.draw.circle(surface, (255, 255, 255), (ox - r // 3, oy - r // 3), max(2, r // 4))

    def _draw_hands(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        for ctrl in world.hand_controllers.values():
            if not ctrl.active:
                continue
            self._draw_single_hand(surface, ctrl, world.sim_time)

    def _draw_single_hand(self, surface: pygame.Surface, ctrl: DynamicHandController, t: float) -> None:
        color = ctrl.accent_color
        hx, hy = float(ctrl.body.position.x), float(ctrl.body.position.y)
        angle = float(ctrl.body.angle)

        # Halo magnético si el gesto es FIST
        if ctrl.is_fist:
            ring_r = int(68 + 12 * math.sin(t * 7.0))
            pygame.draw.circle(surface, (110, 82, 18), (int(hx), int(hy)), ring_r, width=2)

        # Línea de agarre elástica si el gesto es PINCH y tiene objeto capturado
        if ctrl.grab_joint is not None and ctrl.grabbed_body is not None:
            gx, gy = float(ctrl.grabbed_body.position.x), float(ctrl.grabbed_body.position.y)
            pygame.draw.line(surface, PINCH_PURPLE, (int(hx), int(hy)), (int(gx), int(gy)), 3)
            pygame.draw.circle(surface, PINCH_PURPLE, (int(gx), int(gy)), 22, width=2)

        # Polígono real del cuerpo dinámico de Pymunk
        verts = [ctrl.body.local_to_world(v) for v in ctrl.shape.get_vertices()]
        poly_pts = [(int(p.x), int(p.y)) for p in verts]
        fill = tuple(max(24, c // 3) for c in color)
        pygame.draw.polygon(surface, fill, poly_pts)
        pygame.draw.polygon(surface, color, poly_pts, width=3)

        # Flecha normal mostrando la orientación de la pala
        nx, ny = math.sin(angle), -math.cos(angle)
        tip_x, tip_y = hx + nx * 46.0, hy + ny * 46.0
        pygame.draw.line(surface, (255, 255, 255), (int(hx), int(hy)), (int(tip_x), int(tip_y)), 2)
        pygame.draw.circle(surface, color, (int(tip_x), int(tip_y)), 4)

        # Telemetría compacta sobre la mano: posición y ángulo
        deg = math.degrees(angle)
        tag = f"M{ctrl.hand_id + 1} {ctrl.current_gesture.name} ({int(hx)},{int(hy)}) {deg:+.0f}°"
        lbl = self.font_small.render(tag, True, TEXT_PRIMARY)
        surface.blit(lbl, (int(hx) - lbl.get_width() // 2, int(hy) + 22))

    def _draw_effects(self, surface: pygame.Surface) -> None:
        for p in self.particles:
            fade = max(0.0, p.ttl / max(0.01, p.max_ttl))
            col = tuple(int(c * fade) for c in p.color)
            pygame.draw.circle(surface, col, (int(p.x), int(p.y)), max(1, int(p.radius * fade)))

        for pop in self.popups:
            lbl = self.font_popup.render(pop.text, True, pop.color)
            surface.blit(lbl, lbl.get_rect(center=(int(pop.x), int(pop.y))))

    def _draw_pip(
        self,
        surface: pygame.Surface,
        annotated_rgb: Optional[np.ndarray],
        camera_status: str,
    ) -> None:
        pip_w, pip_h = 256, 176
        pip_x = self.width - pip_w - 22
        pip_y = self.height - pip_h - 22
        panel = pygame.Rect(pip_x, pip_y, pip_w, pip_h)

        pygame.draw.rect(surface, (14, 18, 34), panel, border_radius=8)
        if annotated_rgb is not None:
            cam_surf = self._rgb_to_surface(annotated_rgb, (pip_w - 6, pip_h - 28))
            surface.blit(cam_surf, (pip_x + 3, pip_y + 24))
        else:
            msg = self.font_small.render("Sin feed de cámara", True, TEXT_MUTED)
            surface.blit(msg, msg.get_rect(center=(pip_x + pip_w // 2, pip_y + pip_h // 2 + 6)))

        pygame.draw.rect(surface, HUD_BORDER, panel, width=2, border_radius=8)
        header = self.font_small.render(camera_status[:34], True, TEXT_ACCENT)
        surface.blit(header, (pip_x + 8, pip_y + 5))

    def _draw_hud(
        self,
        surface: pygame.Surface,
        world: PhysicsWorld,
        input_label: str,
        fps: float,
        ar_mode: bool,
        debug_draw: bool,
        muted: bool,
    ) -> None:
        pygame.draw.rect(surface, HUD_BG, pygame.Rect(0, 0, self.width, HUD_HEIGHT))
        pygame.draw.line(surface, HUD_BORDER, (0, HUD_HEIGHT), (self.width, HUD_HEIGHT), 2)

        title = self.font_title.render(world.level_name, True, TEXT_PRIMARY)
        surface.blit(title, (16, 10))
        sub = self.font_small.render(world.level_description[:72], True, TEXT_MUTED)
        surface.blit(sub, (16, 36))

        # Bloque central: Puntuación, Combo y Metas
        if world.mode == "campaign":
            goal_txt = f"Metas: {world.goals_scored}/{world.target_goals}"
        else:
            goal_txt = f"Orbes: {len(world.orbs)} | Bloques: {len(world.blocks)}"
        score_txt = f"Puntos: {world.score}   x{world.combo}   {goal_txt}"
        score_lbl = self.font_hud.render(score_txt, True, TEXT_ACCENT)
        surface.blit(score_lbl, (515, 11))

        grav_lbl = self.font_small.render(f"Gravedad: {world.gravity_name}   |   Entrada: {input_label}", True, TEXT_PRIMARY)
        surface.blit(grav_lbl, (515, 36))

        # Bloque derecho: flags activos + FPS + ayuda
        flags = []
        if ar_mode:
            flags.append("AR")
        if debug_draw:
            flags.append("DBG")
        if muted:
            flags.append("MUTE")
        flags_str = f"[{' '.join(flags)}] " if flags else ""
        right_top = self.font_hud.render(f"{flags_str}{fps:4.0f} FPS", True, TEXT_PRIMARY)
        surface.blit(right_top, (self.width - right_top.get_width() - 16, 11))
        right_bot = self.font_small.render("H: Ayuda | 1/2: Modo | G: Gravedad", True, TEXT_MUTED)
        surface.blit(right_bot, (self.width - right_bot.get_width() - 16, 36))

    def _draw_level_complete_banner(self, surface: pygame.Surface, world: PhysicsWorld) -> None:
        box = pygame.Rect(self.width // 2 - 280, self.height // 2 - 70, 560, 140)
        pygame.draw.rect(surface, (16, 28, 44), box, border_radius=14)
        pygame.draw.rect(surface, GOAL_COLOR, box, width=3, border_radius=14)

        t1 = self.font_banner.render(f"¡{world.level_name} completado!", True, GOAL_COLOR)
        t2 = self.font_hud.render("Pulsa N para el siguiente nivel o R para repetir", True, TEXT_PRIMARY)
        surface.blit(t1, t1.get_rect(center=(box.centerx, box.centery - 22)))
        surface.blit(t2, t2.get_rect(center=(box.centerx, box.centery + 24)))

    def _draw_help_overlay(self, surface: pygame.Surface) -> None:
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((6, 10, 20, 210))
        surface.blit(overlay, (0, 0))

        box = pygame.Rect(150, 95, self.width - 300, self.height - 170)
        pygame.draw.rect(surface, (18, 24, 42), box, border_radius=14)
        pygame.draw.rect(surface, TEXT_ACCENT, box, width=2, border_radius=14)

        lines = [
            ("CONTROLES Y GESTOS (SIPC PRÁCTICA 3)", self.font_title, TEXT_ACCENT),
            ("", self.font_small, TEXT_PRIMARY),
            ("GESTOS CON MEDIAPIPE HANDS (hasta 2 manos):", self.font_hud, TEXT_PRIMARY),
            ("  • Palma abierta : Mueve y rota la pala física 2D (posición + ángulo)", self.font_small, TEXT_PRIMARY),
            ("  • Pinza (4 + 8) : Agarra el orbe o caja más cercana y lánzalo al soltar", self.font_small, TEXT_PRIMARY),
            ("  • Puño cerrado  : Modo Fuerza + Imán dorado (atrae orbes y golpea más fuerte)", self.font_small, TEXT_PRIMARY),
            ("  • Victoria (V)  : Lanza un nuevo orbe en la dirección de tu mano", self.font_small, TEXT_PRIMARY),
            ("  • Pulgar arriba : Cambia la gravedad (Tierra / Lunar / Cero / Invertida)", self.font_small, TEXT_PRIMARY),
            ("", self.font_small, TEXT_PRIMARY),
            ("TECLADO Y MODOS DE VISUALIZACIÓN:", self.font_hud, TEXT_PRIMARY),
            ("  • 1 / 2       : Campaña (3 niveles) / Sandbox libre", self.font_small, TEXT_PRIMARY),
            ("  • N / P / R   : Siguiente nivel / Anterior / Reiniciar nivel", self.font_small, TEXT_PRIMARY),
            ("  • B / C / D   : Fondo Cámara AR / Mostrar PiP / Debug Pymunk", self.font_small, TEXT_PRIMARY),
            ("  • O / X / T   : Crear Orbe / Caja dinámica / Triángulo dinámico", self.font_small, TEXT_PRIMARY),
            ("  • G / M / K   : Ciclar Gravedad / Silenciar Audio / Alternar Ratón-Cámara", self.font_small, TEXT_PRIMARY),
            ("  • Ratón (K)   : Mover pala, Rueda o Q/E rotar, Clic Izq Pinza, Clic Der Puño", self.font_small, TEXT_PRIMARY),
            ("", self.font_small, TEXT_PRIMARY),
            ("Pulsa H para cerrar esta ayuda", self.font_hud, GOAL_COLOR),
        ]

        y = box.top + 24
        for text, font, col in lines:
            if text:
                lbl = font.render(text, True, col)
                surface.blit(lbl, (box.left + 28, y))
            y += 27
