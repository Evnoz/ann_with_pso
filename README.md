# Artificial Neural Network with Particle Swarm Optimization

This project contains the different files to run the Biologically-Inspired Computation coursework made for Heriot-Watt University.


## Description

This project consists of combining both Artificial Neural Networks (ANN) and Particle Swarm Optimization (PSO) to carry out a specific task.
The current task is to predict if an image on a banknote is forged from the provided dataset (/datasets/data_banknote_authentication.txt).

With this objective in mind, the scripts are divided in multiple scripts:
- neural_network.py: contains the NeuralNetwork class which can be used with backpropagation.
- pso.py: contains the PSO class which can run independantly from the ANN.
- pso_nn.py: contains the PSO_NN class, child of NeuralNetwork which uses the PSO class to train the ANN.
- activation_functions.py: contains the different ActivationFunction classes.
- coursework.py: trains and tests on the provided dataset using the PSO_NN class and a standard 70/30 split between training and test sets.
- experiments.py: tests different hyperparameters and its consequences and export the data to a csv.


## Getting Started

### Dependencies

This project was developped on Python 3.14.7

* numpy library
* standard numpy libraries (time, collection)
* pandas library for experiments.py 
* experiments results will be in /experiments_results


### Installing

* Dataset needs to be in /datasets
* Path and file needs to be updated in coursework.py if needed


### Executing program

To train and test the current dataset, execute
```
python3 coursework.py
```