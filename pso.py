from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
FitnessFunction = Callable[[FloatArray], float]


class PSO:
    """
    Particle Swarm Optimization (PSO) Algorithm.
    Uses the Algorithm 39 of 'Essential of Metaheuristics - Second Edition' by Sean Luke
    """
    
    def __init__(
            self, 
            swarm_size:int, 
            alpha:float, 
            beta:float, 
            gamma:float, 
            delta:float, 
            epsilon:float
            ) -> None:

        """
        Initializes the Particle Swarm Optimization (PSO) algorithm parameters.

        Parameters
        ----------
            swarm_size: `int`
                size of the swarm of particles.
            
            alpha: `float`
                proportion of velocity to be retained.
            
            beta: `float`
                proportion of personal best to be retained.

            gamma: `float`
                proportion of the informants' to be retained.
            
            delta: `float`
                proportion of global best to be retained.

            epsilon: `float`
                jumpsize of a particle.

        Returns
        -------
            None
        """

        # initialization of PSO (line 1-6 of algorithm)
        self.swarm_size = swarm_size
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon



    def init_pso(
            self, 
            n_dim:int, 
            n_informants:int, 
            box_size:float=5
            ) -> None:
        
        """
        Creates the swarm of particles for the PSO.

        Parameters
        ----------
            n_dim: `int`
                dimension of the particle.

            n_informants: `int`
                number of informants per particle.

            box_size: `float`, optional
                limit of the box of the particle (-box_size,box_size).

        Returns
        -------
            None
        """

        # this block initializes the particles, corresponding to lines 7-9 of algorithm
        # parameters of a particle
        self.n_dim = n_dim
        self.n_informants = n_informants
        particle_width = 2 * n_dim + n_informants
        
        # creation of particles
        self.particles = np.empty((self.swarm_size, particle_width), dtype=float)

        # random coordinates and velocity
        self.particles[:, :n_dim] = np.random.uniform(-box_size, box_size, (self.swarm_size, n_dim))
        self.particles[:, n_dim:2*n_dim] = np.random.uniform(-box_size, box_size, (self.swarm_size, n_dim))

        # add random informants id
        # informants may include the particle itself or duplicate of the same particle.
        self.particles[:, 2*n_dim:] = np.random.randint(
            0, self.swarm_size, (self.swarm_size, n_informants)
        )

        # init particles personal best
        self.personal_best_particles = self.particles[:, :n_dim].copy()
        self.personal_best_fitness = np.full(self.swarm_size, np.inf)




    def train_pso(
            self, 
            fitness:FitnessFunction, 
            n_epochs:int=100, 
            box:bool=False, 
            box_size:float=5
            ) -> FloatArray | None:
        
        """
        Trains the PSO according to minimize the fitness function.

        Parameters
        ----------
            fitness: `FitnessFunction`
                Function that maps a particle position to a scalar fitness value.

            n_epochs: `int`, optional
                number of epochs of training

            box: `bool`, optional
                if True, particle will be contained in a box of 2*size
            
            box_size: `float`, optional
                size of the box (-size,size)

        Returns
        -------
            `FloatArray` or `None`
                Best particle position, or None if no epoch was run.
        """

        # reset best particle (line 10)
        self.best: FloatArray | None = None

        # best particle fitness
        # CAREFUL if maximization problem (should be -inf)
        self.best_fitness = float("inf")

        # iterate until max number of epochs or best fitness is 0
        epoch = 0
        while epoch < n_epochs and self.best_fitness > 0:
            # separate particles position, velocities and informants
            positions = self.particles[:, :self.n_dim]
            velocities = self.particles[:, self.n_dim:2*self.n_dim]
            informants_id = self.particles[:, 2*self.n_dim:].astype(np.intp)

            # calculate fitness of all particles (line 12-13)
            fitness_values = np.fromiter(
                (np.asarray(fitness(position)).item() for position in positions),
                dtype=float,
                count=self.swarm_size,
            )

            # search smallest new fitness
            # argmin needs to be argmax if maximization problem
            best_index = int(np.argmin(fitness_values))

            # update best particle and fitness if needed (line 14-15)
            # '<' should be '>' if maximization problem
            if fitness_values[best_index] < self.best_fitness:
                self.best_fitness = fitness_values[best_index]
                self.best = positions[best_index].copy()

            if self.best is None:
                raise RuntimeError("PSO did not find a finite fitness value.")

            # update particles personal best if needed (line 17)
            improved = fitness_values < self.personal_best_fitness
            self.personal_best_particles[improved] = positions[improved]
            self.personal_best_fitness[improved] = fitness_values[improved]

            # find best informant (line 18)
            # argmin needs to be argmax if maximization problem
            informant_fitness = self.personal_best_fitness[informants_id]
            best_informant_indices = informants_id[
                np.arange(self.swarm_size),
                np.argmin(informant_fitness, axis=1),
            ]
            x_informant = self.personal_best_particles[best_informant_indices]

            # update velocity (line 20-24)
            b = np.random.uniform(0, self.beta, (self.swarm_size, self.n_dim))
            c = np.random.uniform(0, self.gamma, (self.swarm_size, self.n_dim))
            d = np.random.uniform(0, self.delta, (self.swarm_size, self.n_dim))
            velocities[:] = (
                self.alpha * velocities
                + b * (self.personal_best_particles - positions)
                + c * (x_informant - positions)
                + d * (self.best - positions)
            )

            # update positions (line 25-26)
            positions += self.epsilon * velocities


            # if particles are constrained in a box
            if box:
                # bounce until back in box limits
                while True:
                    # bounce on upper limit or lower limit
                    above = positions > box_size
                    below = positions < -box_size
                    hit = above | below

                    # stop when no hit
                    if not np.any(hit):
                        break

                    # rebound = limit - (position - limit) with limit = +/- size
                    positions[above] = 2 * box_size - positions[above]
                    positions[below] = -2 * box_size - positions[below]

                    # bounce velocity of the dimension as well
                    velocities[hit] *= -1

            # update epoch (line 27)
            # print(f"epoch:{epoch}")
            epoch += 1

        # return best particle (line 28)
        return self.best

