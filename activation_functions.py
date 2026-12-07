import numpy as np
from numpy.typing import NDArray

# type 
FloatArray = NDArray[np.float64]


class ActivationFunction:
    """Parent Class for activation functions."""

    def fun(self, x: FloatArray) -> FloatArray:
        """Returns the activation applied element-wise to `x`."""
        raise NotImplementedError

    def deriv(self, x: FloatArray) -> FloatArray:
        """Returns the element-wise derivative evaluated at `x`."""
        raise NotImplementedError

    def __str__(self) -> str:
        return "Base Activation Function"


class Sigmoid(ActivationFunction):
    """Logistic sigmoid activation."""

    def fun(self, x: FloatArray) -> FloatArray:
        """Calculates sigmoid(x)."""
        return 1 / (1 + np.exp(-x))

    def deriv(self, x: FloatArray) -> FloatArray:
        """Calculates the derivative of sigmoid(x)."""
        fx = self.fun(x)
        return fx * (1 - fx)

    def __str__(self) -> str:
        return "Sigmoid"


class Id(ActivationFunction):
    """Identity activation."""

    def fun(self, x: FloatArray) -> FloatArray:
        """Returns x."""
        return x

    def deriv(self, x: FloatArray) -> FloatArray:
        """Returns array of ones."""
        return np.ones_like(x)

    def __str__(self) -> str:
        return "Id"


class Tanh(ActivationFunction):
    """Hyperbolic tangent activation."""

    def fun(self, x: FloatArray) -> FloatArray:
        """Calculates tanh(x)."""
        return 2 / (1 + np.exp(-2 * x)) - 1

    def deriv(self, x: FloatArray) -> FloatArray:
        """Calculates the derivative of tanh(x)."""
        fx = self.fun(x)
        return 1 - fx**2

    def __str__(self) -> str:
        return "Tanh"


class ReLu(ActivationFunction):
    """Rectified linear unit activation."""

    def fun(self, x: FloatArray) -> FloatArray:
        """Calculates max(0, x) element-wise."""
        return np.maximum(x, 0.0)

    def deriv(self, x: FloatArray) -> FloatArray:
        """Calculates the element-wise derivative of ReLU(x)."""
        return np.where(x < 0, 0.0, 1.0)

    def __str__(self) -> str:
        return "ReLu"
