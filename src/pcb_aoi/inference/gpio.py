"""Conveyor reject signalling.

A board that passes drives the reject line LOW and stays on the belt; a failing
board drives it HIGH to fire the reject arm. The simulated backend just records
state so the pipeline runs anywhere; the Raspberry Pi backend talks to real
hardware when it's present.
"""
from __future__ import annotations

from collections.abc import Callable


class GpioBackend:
    def pass_board(self) -> None:
        raise NotImplementedError

    def fail_board(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        """Release the hardware."""


class SimulatedGpio(GpioBackend):
    def __init__(self, pin: int = 7, logger: Callable[[str], None] | None = None):
        self.pin = pin
        self.state: str | None = None
        self._log = logger

    def pass_board(self) -> None:
        self.state = "LOW"
        if self._log:
            self._log(f"gpio{self.pin} -> LOW (pass, board released)")

    def fail_board(self) -> None:
        self.state = "HIGH"
        if self._log:
            self._log(f"gpio{self.pin} -> HIGH (fail, reject arm)")


class RaspberryPiGpio(GpioBackend):
    def __init__(self, pin: int = 7):
        try:
            import RPi.GPIO as GPIO
        except Exception as exc:
            raise RuntimeError("RPi.GPIO unavailable; use SimulatedGpio") from exc
        self._gpio = GPIO
        self.pin = pin
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

    def pass_board(self) -> None:
        self._gpio.output(self.pin, self._gpio.LOW)

    def fail_board(self) -> None:
        self._gpio.output(self.pin, self._gpio.HIGH)

    def close(self) -> None:
        self._gpio.cleanup(self.pin)


GPIO_BACKENDS = {"simulated": SimulatedGpio, "raspberrypi": RaspberryPiGpio}
