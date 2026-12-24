#!/usr/bin/env python3
"""AURA · Motor FDIR / Go-No-Go.

Evalúa un diccionario de telemetría contra el estado actual de la secuencia y
emite una decisión GO / HOLD / ABORT con el estado siguiente sugerido, los
motivos legibles y el estado de cada subsistema.

Regla de oro: este módulo NO simula física ni dibuja pantallas. Solo consume el
dict de telemetría que produce `simulator.py` (o cualquier fuente equivalente)
y el estado actual del control. Es una función pura + un registro de eventos.

Contrato de entrada (claves usadas; el resto se ignora):
    pressure_bar : 250-320 normal, > 350 aborto
    temp_k       : 90-110 normal, > 140 aborto
    wind_ms      : ~8 normal, > 18 hold

Solo librería estándar de Python (sin dependencias externas).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Literal, Optional, Tuple, TypedDict

__all__ = [
    "Decision",
    "Evaluation",
    "EventLog",
    "LoggedEvent",
    "VALID_STATES",
    "CHECK_NAMES",
    "evaluate_telemetry",
]

# --------------------------------------------------------------------------- #
# Contrato del sistema
# --------------------------------------------------------------------------- #

Decision = Literal["GO", "HOLD", "ABORT"]

VALID_STATES = ("IDLE", "COUNTDOWN", "HOLD", "IGNITION", "LIFTOFF", "ABORT")
CHECK_NAMES = ("propulsion", "temperature", "weather")

# Umbrales de telemetría (bar / K / m/s). Ver SPEC.md.
PRESSURE_MIN_BAR = 250.0
PRESSURE_MAX_BAR = 320.0
PRESSURE_ABORT_BAR = 350.0

TEMP_MIN_K = 90.0
TEMP_MAX_K = 110.0
TEMP_ABORT_K = 140.0

WIND_HOLD_MS = 18.0


class Evaluation(TypedDict):
    """Resultado estructurado de una evaluación FDIR."""

    decision: Decision
    next_state: str
    reasons: List[str]
    checks: Dict[str, Decision]


class LoggedEvent(TypedDict):
    """Entrada del registro de eventos."""

    timestamp: str
    decision: Decision
    next_state: str
    reasons: List[str]


# --------------------------------------------------------------------------- #
# Transiciones sugeridas: _NEXT_STATE[decisión][estado actual] -> siguiente
# --------------------------------------------------------------------------- #

_NEXT_STATE: Dict[str, Dict[str, str]] = {
    "GO": {
        "IDLE": "COUNTDOWN",       # autorizado a iniciar la secuencia
        "COUNTDOWN": "COUNTDOWN",  # la cuenta atrás continúa
        "HOLD": "COUNTDOWN",       # se reanuda / recicla la cuenta atrás
        "IGNITION": "IGNITION",    # el encendido sigue (LIFTOFF lo decide la física)
        "LIFTOFF": "LIFTOFF",
        "ABORT": "ABORT",          # ABORT es enclavado: exige reset manual
    },
    "HOLD": {
        "IDLE": "IDLE",            # ya está a la espera: nada que congelar
        "COUNTDOWN": "HOLD",
        "HOLD": "HOLD",
        "IGNITION": "HOLD",        # se corta el encendido antes de LIFTOFF
        "LIFTOFF": "LIFTOFF",      # en vuelo no existe HOLD: solo alerta
        "ABORT": "ABORT",
    },
    "ABORT": {state: "ABORT" for state in VALID_STATES},
}


# --------------------------------------------------------------------------- #
# Utilidades numéricas
# --------------------------------------------------------------------------- #

def _number(value: object) -> Optional[float]:
    """Convierte a float finito; ``None`` si el dato falta o es inválido."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]  # acepta "285.4" de la web
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fmt(value: float) -> str:
    """Formatea un umbral sin ceros decorativos (350.0 -> "350")."""
    return f"{value:g}"


# --------------------------------------------------------------------------- #
# Chequeos por subsistema: devuelven (estado, motivos)
# --------------------------------------------------------------------------- #

def _check_propulsion(telemetry: Dict[str, object]) -> Tuple[Decision, List[str]]:
    pressure = _number(telemetry.get("pressure_bar"))
    if pressure is None:
        return "HOLD", ["pressure_bar no disponible (dato ausente o no numérico)"]
    if pressure > PRESSURE_ABORT_BAR:
        return "ABORT", [f"pressure_bar > {_fmt(PRESSURE_ABORT_BAR)} (valor={_fmt(pressure)})"]
    if not PRESSURE_MIN_BAR <= pressure <= PRESSURE_MAX_BAR:
        return "HOLD", [
            "pressure_bar fuera de banda nominal "
            f"[{_fmt(PRESSURE_MIN_BAR)}, {_fmt(PRESSURE_MAX_BAR)}] (valor={_fmt(pressure)})"
        ]
    return "GO", []


def _check_temperature(telemetry: Dict[str, object]) -> Tuple[Decision, List[str]]:
    temp = _number(telemetry.get("temp_k"))
    if temp is None:
        return "HOLD", ["temp_k no disponible (dato ausente o no numérico)"]
    if temp > TEMP_ABORT_K:
        return "ABORT", [f"temp_k > {_fmt(TEMP_ABORT_K)} (valor={_fmt(temp)})"]
    if not TEMP_MIN_K <= temp <= TEMP_MAX_K:
        return "HOLD", [
            "temp_k fuera de banda nominal "
            f"[{_fmt(TEMP_MIN_K)}, {_fmt(TEMP_MAX_K)}] (valor={_fmt(temp)})"
        ]
    return "GO", []


def _check_weather(telemetry: Dict[str, object]) -> Tuple[Decision, List[str]]:
    wind = _number(telemetry.get("wind_ms"))
    if wind is None:
        return "HOLD", ["wind_ms no disponible (dato ausente o no numérico)"]
    if wind > WIND_HOLD_MS:
        return "HOLD", [f"wind_ms > {_fmt(WIND_HOLD_MS)} (valor={_fmt(wind)})"]
    return "GO", []


_CHECKS = (
    ("propulsion", _check_propulsion),
    ("temperature", _check_temperature),
    ("weather", _check_weather),
)


def _normalize_state(current_state: str) -> str:
    """Valida y normaliza el estado actual (``" hold "`` -> ``"HOLD"``)."""
    if not isinstance(current_state, str):
        raise TypeError(
            f"current_state debe ser str, recibido {type(current_state).__name__}"
        )
    state = current_state.strip().upper()
    if state not in VALID_STATES:
        raise ValueError(
            f"Estado inválido: {current_state!r}. Válidos: {', '.join(VALID_STATES)}"
        )
    return state


# --------------------------------------------------------------------------- #
# Función principal
# --------------------------------------------------------------------------- #

def evaluate_telemetry(telemetry: Dict[str, object], current_state: str) -> Evaluation:
    """Evalúa la telemetría y sugiere la siguiente acción de la secuencia.

    El peor subsistema manda: ABORT > HOLD > GO. Un dato faltante o no numérico
    se degrada a HOLD (modo seguro), nunca a ABORT: abortar es solo para límites
    físicos excedidos.

    :param telemetry: dict de telemetría (p. ej. el de ``RocketSimulator``).
    :param current_state: uno de :data:`VALID_STATES`.
    :returns: ``{"decision", "next_state", "reasons", "checks"}``.
    :raises TypeError: si ``telemetry`` no es un dict.
    :raises ValueError: si ``current_state`` no es un estado válido.
    """
    if not isinstance(telemetry, dict):
        raise TypeError(
            f"telemetry debe ser un dict, recibido {type(telemetry).__name__}"
        )
    state = _normalize_state(current_state)

    checks: Dict[str, Decision] = {}
    reasons: List[str] = []
    for name, check in _CHECKS:
        status, check_reasons = check(telemetry)
        checks[name] = status
        reasons.extend(check_reasons)

    decision: Decision = "GO"
    if "ABORT" in checks.values():
        decision = "ABORT"
    elif "HOLD" in checks.values():
        decision = "HOLD"
    else:
        reasons.append(
            "telemetría nominal en propulsion, temperature y weather"
        )

    if state == "ABORT" and decision != "ABORT":
        reasons.append(
            "estado ABORT enclavado: requiere reset manual antes de reanudar"
        )

    next_state = _NEXT_STATE[decision][state]
    if state == "LIFTOFF" and decision == "HOLD":
        reasons.append(
            "HOLD no aplicable tras LIFTOFF: se mantiene el vuelo y se registra la alerta"
        )

    return {
        "decision": decision,
        "next_state": next_state,
        "reasons": reasons,
        "checks": checks,
    }


# --------------------------------------------------------------------------- #
# Registro de eventos
# --------------------------------------------------------------------------- #

def _copy_event(event: LoggedEvent) -> LoggedEvent:
    return {
        "timestamp": event["timestamp"],
        "decision": event["decision"],
        "next_state": event["next_state"],
        "reasons": list(event["reasons"]),
    }


class EventLog:
    """Registro append-only de evaluaciones FDIR, en orden cronológico."""

    def __init__(self) -> None:
        self._events: List[LoggedEvent] = []

    def record(
        self,
        result: Evaluation,
        timestamp: Optional[datetime] = None,
    ) -> LoggedEvent:
        """Añade una evaluación (con la marca de tiempo UTC si no se pasa una)."""
        moment = timestamp or datetime.now(timezone.utc)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)

        event: LoggedEvent = {
            "timestamp": moment.isoformat(timespec="seconds"),
            "decision": result["decision"],
            "next_state": result["next_state"],
            "reasons": list(result["reasons"]),
        }
        self._events.append(event)
        return _copy_event(event)

    @property
    def events(self) -> List[LoggedEvent]:
        """Copia del registro completo (lista lista para serializar)."""
        return [_copy_event(event) for event in self._events]

    def last(self) -> Optional[LoggedEvent]:
        """Último evento registrado, o ``None`` si el registro está vacío."""
        return _copy_event(self._events[-1]) if self._events else None

    def clear(self) -> None:
        self._events.clear()

    def to_json(self, indent: int = 2) -> str:
        """Serializa el registro completo a JSON."""
        return json.dumps(self.events, ensure_ascii=False, indent=indent)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[LoggedEvent]:
        return iter(self.events)


# --------------------------------------------------------------------------- #
# Prueba rápida: 3 casos (GO, HOLD, ABORT)
# --------------------------------------------------------------------------- #

CASES: Tuple[Tuple[str, Dict[str, object], str, str, str], ...] = (
    (
        "1 · TELEMETRÍA NOMINAL",
        {"pressure_bar": 285.0, "temp_k": 98.4, "wind_ms": 7.6},
        "IDLE",
        "GO",
        "COUNTDOWN",
    ),
    (
        "2 · VIENTO ALTO (wind_ms > 18)",
        {"pressure_bar": 289.1, "temp_k": 101.2, "wind_ms": 21.4},
        "COUNTDOWN",
        "HOLD",
        "HOLD",
    ),
    (
        "3 · LÍMITES DE ABORTO (pressure_bar > 350 y temp_k > 140)",
        {"pressure_bar": 362.4, "temp_k": 145.2, "wind_ms": 6.8},
        "COUNTDOWN",
        "ABORT",
        "ABORT",
    ),
)


def _demo() -> None:
    log = EventLog()
    print("AURA - prueba del motor FDIR (rules.py)\n")

    for title, telemetry, state, expected_decision, expected_next in CASES:
        result = evaluate_telemetry(telemetry, state)
        log.record(result)

        print(f"[{title}]")
        print(f"  telemetría : {json.dumps(telemetry, ensure_ascii=False)}")
        print(f"  estado     : {state} -> {result['next_state']}")
        print(f"  decisión   : {result['decision']}")
        print(f"  checks     : {json.dumps(result['checks'], ensure_ascii=False)}")
        for reason in result["reasons"]:
            print(f"  motivo     : {reason}")

        assert result["decision"] == expected_decision, result
        assert result["next_state"] == expected_next, result
        assert result["next_state"] in VALID_STATES, result
        assert set(result["checks"]) == set(CHECK_NAMES), result
        print()

    print(f"OK: {len(CASES)}/{len(CASES)} casos con decisión y estado esperados.")
    print("\nRegistro de eventos:")
    print(log.to_json())


if __name__ == "__main__":
    _demo()
