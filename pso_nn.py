import numpy as np

# for types
from collections.abc import Callable, Sequence
from numpy.typing import NDArray

from neural_network import NeuralNetwork
from pso import PSO
from activation_functions import Sigmoid, Tanh, ReLu, Id, ActivationFunction

# types
FloatArray = NDArray[np.float64]
FitnessFunction = Callable[[FloatArray], float]

class PSO_NN(NeuralNetwork):
    """Train a neural network's weights and optionally activations with PSO."""

    def __init__(
            self, 
            n_input:int, n_output:int, 
            hidden_layers:list[int], 
            pso:PSO, 
            activation_function_bank:Sequence[type[ActivationFunction]]=(
                Sigmoid, Tanh, ReLu, Id
            )
            ) -> None:

        """
        Initializes the Neural Network and parameters needed to use the PSO on the Neural Network.

        Parameters
        ----------
            n_input, n_output: `int`
                number of inputs and outputs of the Neural Network.
            
            hidden_layers: `list[int]`
                Number of nodes in each hidden layer.

            pso: `PSO`
                PSO used to train the Neural Network (already initialized).

            activation_function_bank: `Sequence[type[ActivationFunction]]`
                Activation classes that PSO may select while training.

        Raises
        ------
        ValueError
            The activation-function bank is empty.
        
        Returns
        -------
            None
        """

        # need at least one activation function
        if len(activation_function_bank) < 1:
            raise ValueError("You need at least one activation function to choose from")

        # init NeuralNetwork
        super().__init__(n_input,n_output,hidden_layers,[Id() for _ in range(len(hidden_layers)+1)])
        
        # save pso
        self.pso = pso
        self.train_activation_functions = False

        # size of particle depends on number of weights of ANN
        self.size_particle = 0
        for layer in self.weights:
            for node in layer:
                self.size_particle += len(node)

        self.act_func_list = tuple(activation_function_bank)

        # creates list of intervals corresponding to the activation functions
        # first and last intervals are (-inf, -0.5) and (0.5, inf) so all values are included 
        # and can always be chosen as long as box size of PSO is at least > 0.5
        self.act_func_zones: list[tuple[float, float]] = []
        if len(self.act_func_list) == 1:
            self.act_func_zones.append((-float("inf"), float("inf")))
        else:
            self.act_func_zones.append((-float("inf"), -0.5))
            lower = -0.5
            n_middle_zones = len(self.act_func_list) - 2
            if n_middle_zones:
                step = 1 / n_middle_zones
                for _ in range(n_middle_zones):
                    upper = lower + step
                    self.act_func_zones.append((lower, upper))
                    lower = upper
            self.act_func_zones.append((lower, float("inf")))


    def particle_to_weights(
            self,
            weights: list[FloatArray],
            particle: FloatArray,
        ) -> None:

        """
        Set network weights from a particle and, when enabled, update activations.

        Parameters
        ----------
            weights: `list[FloatArray]`
                Weight matrix for each non-input layer.
            
            particle: `FloatArray`
                One-dimensional particle position containing weights and
                activation functions if enabled.
        
        Returns
        -------
            None

        Raises
        ------
            ValueError
                A particle's activation selector falls outside all configured zones.
        """

        # first dimension of the particle
        pos = 0

        # iterate for each weight
        for i in range(len(weights)):
            for j in range(len(weights[i])):
                for k in range(len(weights[i][j])):
                    # update weight with particle value
                    weights[i][j][k] = particle[pos]
                    pos += 1

        # if we are training the activation functions
        if self.train_activation_functions:
            activation_functions = []
            # for each value of the particle left (n_hidden_layers + output)
            for i in range(-1, -self.n_hidden_layers-2, -1):
                val = particle[i]
                # find corresponding interval of activation function
                new_func_index = next(
                    (
                        j for j, (lower, upper) in enumerate(self.act_func_zones)
                        if lower < val <= upper
                    ),
                    None,
                )
                if new_func_index is None:
                    raise ValueError(f"Particle activation value {val} is outside all zones.")
                # add to new activation functions
                activation_functions.append(self.act_func_list[new_func_index]())

            # update ann
            self.update_activation_functions(activation_functions=activation_functions)


    def create_fitness_function(
            self,
            inputs: FloatArray,
            goal_outputs: FloatArray,
        ) -> FitnessFunction:

        """
        Creates a fitness function for the PSO with the training inputs and outputs.
        Works by comparing the expected outputs with the predicted outputs of the new ANN.

        Parameters
        ----------
            inputs: `FloatArray`
                Input matrix with shape (samples, `n_input`).

            goal_outputs: `FloatArray`
                Expected outputs with shape (samples,) for one output, or
                (samples, `n_output`).

        Returns
        -------
            `FitnessFunction`
                Callable that evaluates a particle's mean squared error.

        Raises
        ------
            ValueError
                `goal_outputs` does not have the expected number of rows and
                output columns. One-dimensional outputs are reshaped for a
                single-output network.
        """

        # if only one output, convert to 1 dimension array
        if goal_outputs.ndim == 1:
            goal_outputs = goal_outputs.reshape(-1, 1)


        # check if shape of output array is correct
        expected_shape = (len(inputs), self.n_output)
        if goal_outputs.shape != expected_shape:
            raise ValueError(
                f"goal_outputs must have shape {expected_shape}, got {goal_outputs.shape}"
            )

        # fitness function
        def fitness(
                particle: FloatArray,
                ) -> float:
            
            """
            Evaluates the fitness of a particle compared to a dataset.

            Parameters
            ----------
                particle: `FloatArray`
                    One-dimensional particle position.

            Returns
            -------
                `float`
                    mean squared error of the predicted output and expected output
            """

            # convert particle to weights
            self.particle_to_weights(self.weights, particle)

            # predict inputs with new ANN
            predictions = np.asarray([
                self.forward_pass(x) for x in inputs
            ], dtype=float)

            # compare expected outputs and predictions
            mse = float(np.mean((goal_outputs - predictions) ** 2))
            return mse

        return fitness
        

    def train_pso(
            self,
            inputs: FloatArray,
            exp_outputs: FloatArray,
            n_epochs: int = 100,
            n_informants: int = 5,
            train_activation_functions: bool = True,
            activation_functions: Sequence[ActivationFunction] | None = None,
            box: bool = False,
            box_size: float = 2,
        ) -> None:
        
        """
        Trains the Neural Network using PSO.

        Parameters
        ----------
            inputs: `FloatArray`
                Training input matrix with shape (samples, `n_input`).

            exp_outputs: `FloatArray`
                Expected outputs with shape (samples,) for one output, or
                (samples, `n_output`).

            n_epochs: `int`, optional
                number of epochs.

            n_informants: `int`, optional
                number of informants of a particle.

            train_activation_functions: `bool`, optional
                if True, PSO will train the activation functions.
            
            activation_functions: `Sequence[ActivationFunction]` or `None`
                Activation instances used when `train_activation_functions` is
                False. Required in that case and ignored otherwise.
            
            box: `bool`, optional
                if True, particle will be contained in a box of 2*size
            
            box_size: `float`, optional
                Half-width of the position bounds when `box` is True.

        Returns
        -------
            None

        Raises
        ------
            ValueError
                `activation_functions` is omitted while activation training is
                disabled, or its length does not match the network's layers.
        """

        self.train_activation_functions = train_activation_functions

        # update size of particle with activation functions or update activation functions depending on train_activation_functions
        n_dim = self.size_particle
        if self.train_activation_functions:
            n_dim += self.n_hidden_layers + 1
        else:
            if activation_functions is None:
                raise ValueError(
                    "activation_functions is required when "
                    "train_activation_functions is False."
                )
            self.update_activation_functions(
                activation_functions=list(activation_functions)
            )

        # initialize PSO parameters
        self.pso.init_pso(n_dim=n_dim, n_informants=n_informants, box_size=box_size)

        # create fitness function
        fitness = self.create_fitness_function(inputs=inputs, goal_outputs=exp_outputs)

        # train and get best particle
        best_particle = self.pso.train_pso(
            fitness=fitness, n_epochs=n_epochs, box=box, box_size=box_size
        )

        if best_particle is None:
            raise RuntimeError("PSO did not run any epochs and produced no particle.")
        self.best_particle = best_particle

        # convert particle to weights for the ANN
        self.particle_to_weights(self.weights, best_particle)