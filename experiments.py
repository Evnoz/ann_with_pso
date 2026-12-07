import time
import numpy as np
import pandas as pd

from activation_functions import *
from pso import PSO
from pso_nn import PSO_NN


def experiment(seed,parameters,train_inputs,train_outputs,test_inputs,test_outputs):
    """
    Trains the ANN with PSO and test it with a training a test sets.

    Parameters
    ----------
    seed : `int`
        seed for randomness
    parameters : `dict`
        parameters of the ANN and PSO
    train_inputs : np.ndarray
        inputs of training set
    train_outputs : np.ndarray
        expected output of training set
    test_inputs : np.ndarray
        inputs of test set
    test_outputs : np.ndarray
        expected output of test set

    Returns
    -------
    (`float`, `float`, `list[ActivationFunction]`)
        Accuracy (0 to 1), training time, activation functions of the ANN after training
    """

    # set seed
    np.random.seed(seed)

    # init PSO
    pso = PSO(
        swarm_size=parameters['swarm_size'],
        alpha=parameters['alpha'],
        beta=parameters['beta'],
        gamma=parameters['gamma'],
        delta=parameters['delta'],
        epsilon=parameters['epsilon']
    )

    # init ANN with PSO
    pso_nn = PSO_NN(
        n_input=4,
        n_output=1,
        hidden_layers=parameters['hidden_layers'],
        pso=pso,
        activation_function_bank=(Sigmoid, Tanh, ReLu)
    )

    # train ANN with PSO and training set and find training time
    t0 = time.time()
    pso_nn.train_pso(
        inputs=train_inputs,
        exp_outputs=train_outputs,
        n_epochs=parameters['n_epochs'],
        n_informants=parameters['n_informants'],
        train_activation_functions=parameters['train_activation_functions'],
        activation_functions=parameters['activation_functions'],
        box=parameters['box'],
        box_size=parameters['box_size']
    )

    training_time = time.time()-t0

    # check accuracy of ANN
    predictions = np.asarray(pso_nn.test_ann(test_inputs)).reshape(-1)
    predicted_labels = (predictions >= 0.5).astype(float)
    accuracy = np.mean(predicted_labels == test_outputs)

    return accuracy,training_time,pso_nn.activation_functions



# default parameters of ANN and PSO
parameters = {
    "swarm_size":25,
    "alpha":0.5,
    "beta":1.4,
    "gamma":1.8,
    "delta":0.6,
    "epsilon":0.8,
    "hidden_layers":[4],
    "n_epochs":30,
    "n_informants":5,
    "train_activation_functions":False,
    "activation_functions":[Sigmoid(),Sigmoid()],
    "box":False,
    "box_size":2
    }


# parameters to change for testing: 1 list of tuples = 1 test
variations = [
    [],

    [("swarm_size",10)],
    [("swarm_size",50)],
    [("swarm_size",100)],
    [("n_epochs",10)],
    [("n_epochs",50)],
    [("n_epochs",100)],
    [("swarm_size",10),("n_epochs",10)],
    [("swarm_size",100),("n_epochs",10)],
    [("swarm_size",50),("n_epochs",50)],

    [("alpha",0.2)],
    [("alpha",1.0)],
    [("alpha",1.5)],
    [("alpha",2.0)],
    
    [("beta",4.0),("gamma",0),("delta",0)],
    [("beta",3.0),("gamma",0.8),("delta",0.2)],
    [("beta",2.0),("gamma",1.4),("delta",0.6)],
    [("beta",0.5),("gamma",2.8),("delta",1.2)],

    [("beta",0),("gamma",4.0),("delta",0)],
    [("beta",0.8),("gamma",3.0),("delta",0.2)],
    [("beta",2.4),("gamma",1.0),("delta",0.8)],
    [("beta",2.8),("gamma",0.5),("delta",1.2)],

    [("beta",0),("gamma",0),("delta",4.0)],
    [("beta",0.5),("gamma",0.5),("delta",3.0)],
    [("beta",1.),("gamma",1.),("delta",2.0)],
    [("beta",1.5),("gamma",1.5),("delta",1.0)],

    [("epsilon",0.2)],
    [("epsilon",0.5)],
    [("epsilon",1.2)],
    [("epsilon",1.6)],

    [("n_informants",2)],
    [("n_informants",8)],
    [("n_informants",12)],

    [("hidden_layers",[2])],
    [("hidden_layers",[8])],
    [("hidden_layers",[2,2]),("activation_functions",[Sigmoid(),Sigmoid(),Sigmoid()])],
    [("hidden_layers",[4,4]),("activation_functions",[Sigmoid(),Sigmoid(),Sigmoid()])],
    [("hidden_layers",[4,8,4]),("activation_functions",[Sigmoid(),Sigmoid(),Sigmoid(),Sigmoid()])],

    [("box",True),("box_size",1)],
    [("box",True),("box_size",2)],
    [("box",True),("box_size",5)],
    [("box",True),("box_size",10)],
    ]


# test of activation functions (and training of activation functions)
variations_activation_functions = [
    [("activation_functions",[Sigmoid(),Sigmoid()])],
    [("activation_functions",[Sigmoid(),Tanh()])],
    [("activation_functions",[Sigmoid(),ReLu()])],
    [("activation_functions",[Tanh(),Tanh()])],
    [("activation_functions",[Tanh(),Sigmoid()])],
    [("activation_functions",[Tanh(),ReLu()])],
    [("activation_functions",[ReLu(),ReLu()])],
    [("activation_functions",[ReLu(),Sigmoid()])],
    [("activation_functions",[ReLu(),Tanh()])],
    [("train_activation_functions",True)],
    ]


if __name__ == "__main__":
    # get dataset, split it randomly between training and test sets
    data = np.loadtxt('./datasets/data_banknote_authentication.txt', delimiter=',')
    rng = np.random.default_rng(42)
    rng.shuffle(data)

    split = int(0.7 * len(data))
    train_data = data[:split]
    test_data = data[split:]
    train_inputs = train_data[:, :-1]
    train_outputs = train_data[:, -1]
    test_inputs = test_data[:, :-1]
    test_outputs = test_data[:, -1]

    # normalize datasets
    feature_mean = train_inputs.mean(axis=0)
    feature_std = train_inputs.std(axis=0)
    train_inputs = (train_inputs - feature_mean) / feature_std
    test_inputs = (test_inputs - feature_mean) / feature_std

    # results
    results = []

    t0_test = time.time()

    print("beginning tests")

    # test hyperparameters on 10 seeds each
    for change in variations:
        for i in range(3):
            # update copy of default parameters
            new_param = parameters.copy()
            for param in change:
                new_param[param[0]] = param[1]

            # test set of parameters with set seed
            accuracy, training_time, activation_functions = experiment(
                    seed=i,
                    parameters=new_param,
                    train_inputs=train_inputs,
                    train_outputs=train_outputs,
                    test_inputs=test_inputs,
                    test_outputs=test_outputs
                    )

            # update "activation_functions" so it is the name and not the class type
            new_param["activation_functions"]=[str(act_fun) for act_fun in activation_functions]

            # add it to the result
            results.append({
                **new_param,
                "accuracy": accuracy,
                "training_time": training_time
            })

    pd.DataFrame(results).to_csv("experiments_results/experiments.csv", index=True)

    results_act_fun = []

    # test activation functions on 20 different seeds
    for change in variations_activation_functions:
        for i in range(2):
            new_param = parameters.copy()
            for param in change:
                new_param[param[0]] = param[1]

            accuracy, training_time, activation_functions = experiment(
                    seed=i,
                    parameters=new_param,
                    train_inputs=train_inputs,
                    train_outputs=train_outputs,
                    test_inputs=test_inputs,
                    test_outputs=test_outputs
                    )

            new_param["activation_functions"]=[str(act_fun) for act_fun in activation_functions]
            
            results_act_fun.append({
                **new_param,
                "accuracy": accuracy,
                "training_time": training_time
            })

    test_time = time.time() - t0_test
            
    print(f"tests done in {test_time}s")
    # export results
    pd.DataFrame(results_act_fun).to_csv("experiments_results/experiments_activation_functions.csv", index=True)
