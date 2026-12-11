"""Punto de entrada CLI para la Práctica 3 de SIPC (MediaPipe + Pymunk)."""

from __future__ import annotations

import argparse

from src.ui.game import Game


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulación física 2D con Pymunk controlada mediante gestos de MediaPipe Hands.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice de la cámara web a utilizar (por defecto: 0).",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Inicia directamente en modo ratón/teclado sin abrir la webcam.",
    )
    parser.add_argument(
        "--ar",
        action="store_true",
        help="Activa desde el inicio el fondo de Realidad Aumentada con la cámara.",
    )
    parser.add_argument(
        "--mode",
        choices=("campaign", "sandbox"),
        default="campaign",
        help="Modo inicial de juego: campaign (3 niveles) o sandbox (libre).",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=1,
        help="Nivel inicial en modo campaña (1-3).",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Desactiva el audio procedural al arrancar.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    game = Game(
        camera_index=args.camera,
        no_camera=args.no_camera,
        ar_mode=args.ar,
        mode=args.mode,
        level=args.level,
        audio_enabled=not args.mute,
    )
    game.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
