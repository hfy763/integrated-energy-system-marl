class IntegratedEnergyError(Exception):
    """Base error for the physical simulation framework."""


class ParameterValidationError(IntegratedEnergyError, ValueError):
    """A physically invalid parameter."""


class PowerFlowNotConvergedError(IntegratedEnergyError, RuntimeError):
    """The IEEE 13-node distribution power flow did not converge."""
