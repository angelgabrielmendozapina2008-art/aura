#!/usr/bin/env python3
"""AURA · Simulador de telemetría de lanzamiento.

Genera datos físicos coherentes para el sistema de control AURA.

Regla de oro: este módulo NO dibuja pantallas ni decide abortos.
Únicamente produce telemetría y reacciona a los fallos inyectados por la
capa de control (rules.py). La decisión de abortar es siempre externa.

Solo librería estándar de Python (sin dependencias externas).
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

# --------------------------------------------------------------------------- #
# Contrato del sistema
# --------------------------------------------------------------------------- #

VALID_STATES = ("IDLE", "COUNTDOWN", "HOLD", "IGNITION", "LIFTOFF", "ABORT")
VALID_FAULTS = ("leak_lox", "high_wind", "sensor_spike")

# Centros de las ventanas nominales. Los límites de aborto (>350 bar,
# >140 K, >18 m/s) los aplica rules.py, no este módulo.
PRESSURE_NOMINAL_BAR = 285.0
TEMP_NOMINAL_K = 100.0
WIND_NOMINAL_MS = 8.0


class RocketSimulator:
    """Simula una cuenta atrás de cohete con telemetría de sensores.

    Cada llamada a :meth:`step` avanza exactamente 1 segundo y devuelve el
    diccionario JSON de telemetría:

        {"timestamp", "t_minus", "pressure_bar", "temp_k",
         "thrust_kn", "wind_ms"}

    El estado de la máquina (IDLE, COUNTDOWN, ...) se expone en
    :attr:`state` y se controla con :meth:`set_state`. El simulador solo
    auto-avanza COUNTDOWN -> IGNITION -> LIFTOFF, que es lógica física de
    encendido, nunca lógica de aborto.

    :param seed: semilla opcional para reproducir exactamente una simulación.
    """

    # Física
    COUNTDOWN_START_S = -30
    THRUST_MAX_KN = 7600.0
    THRUST_RAMP_KN_PER_S = 1500.0

    # Fallo: fuga de LOX (crecimiento progresivo, no lineal)
    LEAK_TEMP_GAIN = 0.16          # K por s^1.7
    LEAK_TEMP_EXPONENT = 1.7
    LEAK_TEMP_MAX_K = 70.0
    LEAK_PRESSURE_LOSS_PER_S = 0.55
    LEAK_PRESSURE_MAX_LOSS = 40.0

    # Fallo: viento alto
    WIND_HIGH_BASE_MS = 18.6
    WIND_HIGH_PEAK_MS = 21.0

    # Fallo: pico de sensor de presión
    SPIKE_PRESSURE_MIN_BAR = 362.0
    SPIKE_DEFAULT_STEPS = 2

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ #
    # Ciclo de vida
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Reinicia la simulación a IDLE / T-30 y limpia todos los fallos."""
        self.state: str = "IDLE"
        self.t_minus: int = self.COUNTDOWN_START_S

        self._clock = datetime.now(timezone.utc)
        self._ticks = 0

        # Magnitudes físicas actuales
        self._pressure = PRESSURE_NOMINAL_BAR
        self._temp = TEMP_NOMINAL_K
        self._thrust = 0.0
        self._wind = WIND_NOMINAL_MS

        # Fallos activos
        self._leak_lox = False
        self._leak_elapsed = 0.0
        self._high_wind = False
        self._wind_ticks = 0
        self._spike_steps = 0

    def set_state(self, state: str) -> None:
        """Fija el estado de la máquina (validado contra VALID_STATES)."""
        if state not in VALID_STATES:
            raise ValueError(f"Estado inválido: {state!r}. Válidos: {VALID_STATES}")
        self.state = state

    # ------------------------------------------------------------------ #
    # Paso de simulación
    # ------------------------------------------------------------------ #
    def step(self) -> Dict[str, object]:
        """Avanza 1 segundo y devuelve el diccionario de telemetría."""
        self._clock += timedelta(seconds=1)
        self._advance_countdown()
        self._update_physics()
        self._auto_stage()
        return self.telemetry()

    def telemetry(self) -> Dict[str, object]:
        """Devuelve la última telemetría sin avanzar el tiempo."""
        return {
            "timestamp": self._clock.isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            ),
            "t_minus": int(self.t_minus),
            "pressure_bar": round(self._pressure, 2),
            "temp_k": round(self._temp, 2),
            "thrust_kn": round(self._thrust, 1),
            "wind_ms": round(self._wind, 2),
        }

    # ------------------------------------------------------------------ #
    # Fallos inyectables
    # ------------------------------------------------------------------ #
    def inject_fault(self, name: str, duration: Optional[int] = None) -> None:
        """Activa un fallo.

        :param name: "leak_lox", "high_wind" o "sensor_spike".
        :param duration: solo para "sensor_spike": nº de muestras del pico.
        """
        if name not in VALID_FAULTS:
            raise ValueError(f"Fallo inválido: {name!r}. Válidos: {VALID_FAULTS}")

        if name == "leak_lox":
            self._leak_lox = True
            self._leak_elapsed = 0.0
        elif name == "high_wind":
            self._high_wind = True
            self._wind_ticks = 0
        else:  # sensor_spike
            self._spike_steps = max(1, duration or self.SPIKE_DEFAULT_STEPS)

    def clear_fault(self, name: str) -> None:
        """Desactiva un fallo concreto."""
        if name not in VALID_FAULTS:
            raise ValueError(f"Fallo inválido: {name!r}. Válidos: {VALID_FAULTS}")

        if name == "leak_lox":
            self._leak_lox = False
            self._leak_elapsed = 0.0
        elif name == "high_wind":
            self._high_wind = False
            self._wind_ticks = 0
        else:  # sensor_spike
            self._spike_steps = 0

    def clear_all_faults(self) -> None:
        """Desactiva todos los fallos a la vez."""
        for name in VALID_FAULTS:
            self.clear_fault(name)

    def active_faults(self) -> List[str]:
        """Lista de fallos activos en este instante."""
        active = []
        if self._leak_lox:
            active.append("leak_lox")
        if self._high_wind:
            active.append("high_wind")
        if self._spike_steps > 0:
            active.append("sensor_spike")
        return active

    # ------------------------------------------------------------------ #
    # Internos
    # ------------------------------------------------------------------ #
    def _advance_countdown(self) -> None:
        """El reloj corre en cuenta atrás y vuelo; se congela en IDLE/HOLD/ABORT."""
        if self.state in ("COUNTDOWN", "IGNITION", "LIFTOFF"):
            self.t_minus += 1

    def _auto_stage(self) -> None:
        """Transiciones físicas de encendido (nunca de aborto)."""
        if self.state == "COUNTDOWN" and self.t_minus >= 0:
            self.state = "IGNITION"
        elif self.state == "IGNITION" and self._thrust >= 0.95 * self.THRUST_MAX_KN:
            self.state = "LIFTOFF"

    def _update_physics(self) -> None:
        rng = self._rng
        self._ticks += 1
        wave = math.sin(self._ticks / 9.0)

        # --- Señales base con ruido de sensor --------------------------- #
        pressure = PRESSURE_NOMINAL_BAR + 6.0 * wave + rng.gauss(0.0, 0.8)
        temp = TEMP_NOMINAL_K + 2.5 * math.sin(self._ticks / 7.0) + rng.gauss(0.0, 0.35)
        wind = (
            WIND_NOMINAL_MS
            + 1.2 * math.sin(self._ticks / 5.0)
            + rng.gauss(0.0, 0.4)
        )

        # --- Empuje: 0 antes de T-0 / encendido -------------------------- #
        if self.state in ("IGNITION", "LIFTOFF"):
            ramped = self._thrust + self.THRUST_RAMP_KN_PER_S + rng.gauss(0.0, 25.0)
            self._thrust = min(self.THRUST_MAX_KN, max(0.0, ramped))
        elif self.state == "ABORT":
            # Corte de motor: el empuje cae de forma brusca pero coherente.
            self._thrust = max(0.0, self._thrust * 0.35)
        else:
            self._thrust = 0.0

        # --- Fallo: fuga de LOX ----------------------------------------- #
        if self._leak_lox:
            self._leak_elapsed += 1.0
            t = self._leak_elapsed
            temp_gain = min(
                self.LEAK_TEMP_MAX_K, self.LEAK_TEMP_GAIN * (t ** self.LEAK_TEMP_EXPONENT)
            )
            pressure_loss = min(
                self.LEAK_PRESSURE_MAX_LOSS, self.LEAK_PRESSURE_LOSS_PER_S * t
            )
            temp += temp_gain
            pressure -= pressure_loss

        # --- Fallo: viento alto ----------------------------------------- #
        if self._high_wind:
            self._wind_ticks += 1
            target = min(
                self.WIND_HIGH_PEAK_MS,
                self.WIND_HIGH_BASE_MS + 0.6 * self._wind_ticks,
            )
            # Ráfaga: entra de golpe y luego se estabiliza con suavizado.
            self._wind = max(self._wind, target)
        else:
            self._wind_ticks = 0
        # El viento decae suavemente hacia su valor de fondo.
        background = WIND_NOMINAL_MS if not self._high_wind else self.WIND_HIGH_BASE_MS
        self._wind += (background - self._wind) * 0.6
        if self._high_wind:
            self._wind = max(self._wind, 18.3)  # contrato: por encima de 18 m/s
        wind = self._wind + rng.gauss(0.0, 0.35)
        if self._high_wind:
            wind = max(wind, 18.2)  # el ruido nunca baja del umbral
        self._wind = max(0.0, wind)

        # --- Fallo: pico de sensor de presión --------------------------- #
        if self._spike_steps > 0:
            self._spike_steps -= 1
            pressure = max(pressure, self.SPIKE_PRESSURE_MIN_BAR) + rng.uniform(0.0, 16.0)

        # --- Guardas físicas ------------------------------------------- #
        self._pressure = max(0.0, pressure)
        self._temp = max(0.0, temp)


# --------------------------------------------------------------------------- #
# Prueba rápida: 10 segundos con un fallo inyectado
# --------------------------------------------------------------------------- #
def _demo() -> None:
    sim = RocketSimulator(seed=42)
    sim.set_state("COUNTDOWN")

    print("AURA - prueba del simulador (10 s)\n")
    print(
        f"{'s':>3} {'t_minus':>7} {'pressure_bar':>12} {'temp_k':>8} "
        f"{'thrust_kn':>10} {'wind_ms':>8}  estado"
    )
    print("-" * 68)

    for second in range(1, 11):
        if second == 4:
            sim.inject_fault("high_wind")
            print(">>> FALLO INYECTADO: high_wind")
        if second == 8:
            sim.clear_fault("high_wind")
            print(">>> FALLO LIMPIADO: high_wind")

        d = sim.step()
        print(
            f"{second:>3} {d['t_minus']:>7} {d['pressure_bar']:>12.2f} "
            f"{d['temp_k']:>8.2f} {d['thrust_kn']:>10.1f} {d['wind_ms']:>8.2f}"
            f"  {sim.state}"
        )

    print("\nTelemetria final:", sim.telemetry())


if __name__ == "__main__":
    _demo()
