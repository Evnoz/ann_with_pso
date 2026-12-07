import numpy as np

# for types
from collections.abc import Sequence
from numpy.typing import NDArray

from activation_functions import ActivationFunction

# types
FloatArray = NDArray[np.float64]


class NeuralNetwork:
    """Fully connected neural network with one activation per non-input layer."""
    
    def __init__(
            self, 
            n_input:int, 
            n_output:int, 
            hidden_layers:list[int], 
            activation_functions:list[ActivationFunction]
            ) -> None:

        """
        Initializes the Neural Network.

        Parameters
        ----------
            n_input, n_output: `int`
                number of inputs and outputs of the Neural Network.
            
            hidden_layers: `list[int]`
                Number of nodes in each hidden layer.

            activation_functions: `list[ActivationFunction]`
                activation functions in each each layer, including output.

        Returns
        -------
            None
        """

        # inputs outputs
        self.n_input = n_input
        self.n_output = n_output

        # hidden layers
        self.hidden_layers = hidden_layers
        self.n_hidden_layers = len(self.hidden_layers)

        # all layers
        self.layers = [self.n_input] + self.hidden_layers + [self.n_output]
        self.n_layers = len(self.layers)

        self.alpha = 0.1

        # init activation functions
        self.update_activation_functions(activation_functions=activation_functions)

        # store activations (a) and pre-activations (z) for backpropagation
        self.a_list: list[FloatArray | None] = [None] * self.n_layers
        self.z_list: list[FloatArray | None] = [None] * self.n_layers

        # creates weights array
        self.weights = self.init_weights()



    def init_weights(
            self
            ) -> list[FloatArray]:
        """
        Create one weight matrix per non-input layer.

        Returns
        -------
            `list[FloatArray]`
                Matrices with shape (nodes in layer, nodes in previous layer + bias).
        """

        weights = []
        # init weights of layer i with layer i-1 (+ bias column)
        for i in range(1, self.n_layers):
            w = np.random.uniform(-1, 1, (self.layers[i], self.layers[i-1] + 1))
            weights.append(w)
        return weights



    def update_activation_functions(
            self, 
            activation_functions:list[ActivationFunction]
            ) -> None:

        """
        Updates the activation functions of the Neural Network.

        Parameters
        ----------
            activation_functions: `list[ActivationFunction]`
                One activation instance for each hidden and output layer.

        Returns
        -------
            None

        Raises
        ------
            ValueError
                number of activation functions must be equal to the number of hidden layers + 1 (output layer).
        """

        if len(activation_functions) != 1+len(self.hidden_layers):
                raise ValueError(f"activation_functions must be a list of ActivationFunction instances. Size must be (number of hidden layer + 1 (output)) = {self.n_hidden_layers+1}")
        
        self.act_func_base= []
        self.act_func_deriv = []

        # updates current activation functions
        self.activation_functions = list(activation_functions)

        # creates lists of base functions and derivatives
        for func in self.activation_functions:
            self.act_func_base.append(func.fun)
            self.act_func_deriv.append(func.deriv)



    def forward_pass(
            self, 
            input:Sequence[float] | FloatArray
            ) -> FloatArray:

        """
        Makes the forward pass of the Neural Network.

        Parameters
        ----------
            input: `Sequence[float]` or `FloatArray`
                One input vector with `n_input` values.

        Returns
        -------
            `FloatArray`
                One output vector.

        Raises
        ------
            ValueError
                Input length differs from `n_input`.
        """

        if len(input) != self.n_input:
            raise ValueError(f"Input should contain {self.n_input} values, got {input}")

        current_input = np.array(input, dtype=float).flatten()
        self.a_list[0] = current_input

        for i in range(1, self.n_layers):
            # Bias is always 1
            inputs_with_bias = np.insert(current_input, 0, 1.0)
            
            # Get z of node
            z = self.weights[i-1] @ inputs_with_bias
            self.z_list[i] = z

            # Transform with activation function
            current_input = self.act_func_base[i-1](z)
            self.a_list[i] = current_input

        output = current_input
        return output



    def backward_propagation(
            self, 
            error:FloatArray
            ) -> None:
        """
        Update weights using the output error vector and forward-pass values.

        Parameters
        ----------
            error: FloatArray
                Difference between predicted and expected output vectors.

        Raises
        ------
        RuntimeError
            ``forward_pass`` has not populated the cached layer values.

        Returns
        -------
            None
        """

        if any(value is None for value in self.a_list) or any(
            value is None for value in self.z_list[1:]
        ):
            raise RuntimeError("forward_pass must run before backward_propagation.")

        activations = [value for value in self.a_list if value is not None]
        pre_activations = [value for value in self.z_list[1:] if value is not None]

        # init deltas
        delta_list: list[FloatArray] = [
            np.zeros(layer_size, dtype=float) for layer_size in self.layers
        ]

        # deltas for output layers
        i = self.n_layers - 1
        delta = self.act_func_deriv[i-1](pre_activations[i-1]) * error
        delta_list[i] = delta

        # deltas for hidden layers
        for i in range(self.n_layers-2, 0, -1):
            # Exclude bias
            w_no_bias = self.weights[i][:, 1:]
            delta = self.act_func_deriv[i-1](pre_activations[i-1]) * (w_no_bias.T @ delta_list[i+1])
            delta_list[i] = delta

        # update all weights
        for i in range(self.n_layers-1):
            prev_activation = activations[i]
            inputs_with_bias = np.insert(prev_activation, 0, 1.0)
            
            self.weights[i] -= self.alpha * np.outer(delta_list[i+1], inputs_with_bias)



    def train_backward_propagation(
            self, 
            inputs:FloatArray, 
            exp_outputs:FloatArray,
            n_epochs:int=10,
            learning_rate:float=0.1
            ) -> None:

        """
        Trains the Neural Network using the dataset and backpropagation.

        Parameters
        ----------
            inputs: `FloatArray`
                Input matrix with shape (samples, `n_input`).
            
            exp_outputs: `FloatArray`
                Expected outputs with shape (samples,) for one output, or
                (samples, `n_output`).

            n_epochs: `int`
                Number of epochs of training of the dataset

            learning_rate: `float`, optional
                learning rate of the backpropagation.

        """
        
        self.alpha = learning_rate
        for _ in range(n_epochs):
            for i in range(len(inputs)):
                output = self.forward_pass(inputs[i])
                # error between predicted and expected values
                e = output - exp_outputs[i]
                self.backward_propagation(e)

    
    def test_ann(
            self, 
            inputs:FloatArray
            ) -> list[FloatArray]:

        """
        Test the Neural Network on a set of inputs.

        Parameters
        ----------
            inputs: `FloatArray`
                Input matrix with shape (samples, `n_input`).

        Returns
        -------
            `list[FloatArray]`
                One output vector per input row.
        """

        y = []
        for i in range(len(inputs)):
            y.append(self.forward_pass(inputs[i]))
        
        return y