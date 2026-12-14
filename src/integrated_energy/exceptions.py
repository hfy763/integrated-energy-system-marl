class IntegratedEnergyError(Exception):
    """Base error for the physical simulation framework."""


class ParameterValidationError(IntegratedEnergyError, ValueError):
    """A physically invalid parameter."""
