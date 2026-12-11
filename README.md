# Práctica 3 SIPC — Interacción Física 2D con MediaPipe Hands y Pymunk

Aplicación interactiva que integra **MediaPipe Hands** (seguimiento de 21 puntos clave de hasta 2 manos en tiempo real) con el motor de física 2D **Pymunk** y renderizado **Pygame** (incluyendo modo **Realidad Aumentada** con cámara de fondo y vista Picture-in-Picture).

---

## Alineación con los Criterios de Evaluación (Presentación)

| Criterio de la rúbrica | Puntos | Cómo se cumple en esta implementación |
|---|---:|---|
| **Posición y orientación de elemento dinámico** | **7 pts** | Cada mano detectada controla una pala `pymunk.Body.DYNAMIC` acoplada a un ancla cinemática mediante juntas `PivotJoint` + `GearJoint` con fuerza finita (`src/physics/world.py`). La posición proviene del centro de la palma (`0, 5, 9, 13, 17`) y la orientación del eje muñeca→corazón (`0 → 9`) con desenvoltura continua (`unwrap_angle`) y suavizado exponencial. |
| **Uso del sistema de colisiones de Pymunk** | **+2 pts** | `CollisionType(IntEnum)`, máscaras `ShapeFilter` y manejadores `begin`, `post_solve` y `separate` en `src/physics/collisions.py` (compatible con Pymunk 6 y 7 vía `space.on_collision` y `add_post_step_callback`): metas (`GOAL_SENSOR`), rotura de bloques por impulso (`arbiter.total_impulse`), bumpers, portales bidireccionales (`PORTAL_A` ↔ `PORTAL_B`), zonas de peligro (`HAZARD`) y esquirlas (`DEBRIS`). |
| **Complejidad de la funcionalidad** | **+2 pts** | 5 gestos invariantes a escala/rotación (`OPEN_PALM`, `PINCH`, `FIST`, `PEACE`, `THUMBS_UP`) con histéresis temporal, soporte bimanual, 3 niveles de campaña + Sandbox libre, modo AR (`B`), debug físico Pymunk (`D`), audio procedural con NumPy y modo fallback ratón/teclado (`K`). |

---

## Instalación y Ejecución

> **Nota importante sobre macOS / Python:** `mediapipe==0.10.21` requiere **Python 3.10–3.12** (no es compatible aún con Python 3.14). Además, si la ruta de tu carpeta contiene el carácter `:` (por ejemplo `INFORMÁTICA 26:27`), `python -m venv` rechaza crear el entorno dentro de esa carpeta; créalo en una ruta sin `:` como `~/.venvs/sipc_practica3`.

```bash
# 1. Crear entorno virtual con Python 3.12 en ruta sin ':'
python3.12 -m venv ~/.venvs/sipc_practica3

# 2. Instalar dependencias
~/.venvs/sipc_practica3/bin/pip install -r requirements.txt

# 3. Ejecutar la aplicación (con webcam)
./run.sh
# o directamente:
~/.venvs/sipc_practica3/bin/python main.py
```

### Opciones CLI útiles

```bash
./run.sh --ar                 # Arranca con fondo de Realidad Aumentada activado
./run.sh --mode sandbox       # Inicia en el laboratorio Sandbox libre
./run.sh --level 2            # Empieza directamente en el Nivel 2
./run.sh --no-camera          # Modo ratón/teclado sin abrir la cámara web
```

---

## Gestos y Controles

### Gestos con la Mano (MediaPipe Hands)
1. **Palma abierta (`OPEN_PALM`)**: Controla la posición `(x, y)` y orientación `θ` de la pala dinámica deflectora.
2. **Pinza (`PINCH`, pulgar `4` + índice `8`)**: Agarra el orbe o caja dinámica más cercana con una junta física temporal para transportarlo y lanzarlo con inercia al soltar.
3. **Puño cerrado (`FIST`)**: Modo **Fuerza + Imán dorado**; atrae suavemente los orbes cercanos y amplifica el impulso de rebote/rotura.
4. **Victoria (`PEACE`, índice + corazón)**: Lanza un nuevo orbe en la dirección de tu mano (con cooldown de `0.9 s`).
5. **Pulgar arriba (`THUMBS_UP`)**: Cambia el preset de gravedad (*Tierra → Lunar → Gravedad Cero → Invertida*).

### Atajos de Teclado y Fallback Ratón
| Tecla / Acción | Función |
|---|---|
| `1` / `2` | Cambiar entre **Campaña (3 niveles)** y **Sandbox libre** |
| `N` / `P` / `R` | Siguiente nivel / Nivel anterior / Reiniciar |
| `B` / `C` / `D` | Alternar fondo **AR** / ventana **PiP** de cámara / **Debug Draw** de Pymunk |
| `G` | Ciclar gravedad manualmente |
| `O` / `Espacio`, `X`, `T` | Crear Orbe, Caja dinámica o Triángulo dinámico |
| `K` | Alternar entre cámara MediaPipe y control manual con ratón |
| `Ratón` (con `K`) | Mover pala; Rueda o `Q`/`E` rotar; Clic Izq = Pinza; Clic Der = Puño |
| `M` / `H` / `ESC` | Silenciar audio / Mostrar ayuda / Salir |

---

## Arquitectura del Proyecto

```text
Practica_3/
├── main.py                      # Punto de entrada CLI (argparse)
├── run.sh                       # Script lanzador automático del entorno
├── requirements.txt             # Dependencias fijadas (MediaPipe, Pymunk, Pygame, OpenCV, NumPy)
├── src/
│   ├── config.py                # Constantes, colores, CollisionType, Gesture, dataclasses
│   ├── vision/
│   │   ├── gesture_recognizer.py # Geometría de 21 landmarks, orientación, unwrap_angle, suavizado
│   │   └── hand_tracker.py      # Hilo de webcam + MediaPipe Hands + fallback ratón
│   ├── physics/
│   │   ├── collisions.py        # Manejadores begin / post_solve / separate (Pymunk 6 y 7)
│   │   ├── world.py             # DynamicHandController (BODY.DYNAMIC + joints) y PhysicsWorld
│   │   └── levels.py            # 3 niveles de campaña + Sandbox libre
│   └── ui/
│       ├── audio.py             # Sintetizador procedural con NumPy y pygame.mixer
│       ├── renderer.py          # Render Pygame, partículas, modo AR, PiP y Debug Pymunk
│       └── game.py              # Bucle principal Game.step_once / Game.run
└── tests/
    └── test_simulation.py       # Suite unittest (gestos, juntas dinámicas, colisiones, smoke UI)
```

---

## Guía de Reparto para el Vídeo de Presentación (Diapositiva 10)

> Recuerda que en el vídeo deben verse los integrantes del grupo, la funcionalidad ejecutándose y **todos los miembros deben explicar su parte del código** de forma proporcional.

### Opción A — Grupo de 2 personas
1. **Integrante 1 (Visión por Computador + Entrada):**
   - `src/vision/hand_tracker.py`: Hilo de captura OpenCV, efecto espejo, inferencia con `mp.solutions.hands` y dibujo de los 21 landmarks en el PiP.
   - `src/vision/gesture_recognizer.py`: Cálculo del centro de la palma (`0,5,9,13,17`), ángulo de orientación (`0→9`), clasificación invariante a escala/rotación de los 5 gestos, desenvoltura de ángulo y filtro exponencial/histéresis.
2. **Integrante 2 (Motor de Física 2D + Colisiones + Interfaz):**
   - `src/physics/world.py`: Control del cuerpo `pymunk.Body.DYNAMIC` mediante ancla cinemática, `PivotJoint` y `GearJoint`, además del agarre `PINCH` y el campo magnético `FIST`.
   - `src/physics/collisions.py` y `src/physics/levels.py`: Manejadores de colisión (`begin`, `post_solve`, `separate`), cálculo de impulso para romper bloques, portales, metas y niveles.
   - `src/ui/renderer.py` y `src/ui/game.py`: Bucle Pygame, modo AR, debug draw de Pymunk y audio procedural.

### Opción B — Grupo de 3 personas
1. **Integrante 1 (Visión y Gestos):** `src/vision/hand_tracker.py` y `src/vision/gesture_recognizer.py` (MediaPipe, 21 puntos clave, orientación, suavizado e histéresis).
2. **Integrante 2 (Física y Colisiones Pymunk):** `src/physics/world.py` y `src/physics/collisions.py` (`Body.DYNAMIC`, `PivotJoint`, `GearJoint`, `on_collision`, `add_post_step_callback`, impulso y portales).
3. **Integrante 3 (Niveles, Renderizado AR, Audio y Bucle):** `src/physics/levels.py`, `src/ui/renderer.py`, `src/ui/audio.py`, `src/ui/game.py` y `main.py`.

---

## Tests Automatizados

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy ~/.venvs/sipc_practica3/bin/python -m unittest discover -s tests -v
```
