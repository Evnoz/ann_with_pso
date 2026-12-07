from activation_functions import Sigmoid, Tanh, ReLu, Id
from pso_nn import PSO_NN
from pso import PSO

import numpy as np


if __name__ == "__main__":
    # seed for reproductibility
    seed = 42

    # get file
    data = np.loadtxt('./datasets/data_banknote_authentication.txt', delimiter=',')
    rng = np.random.default_rng(seed=seed)
    rng.shuffle(data)
    np.random.seed(seed)

    # split randomly between a training and test dataset
    split = int(0.7 * len(data))
    train_data = data[:split]
    test_data = data[split:]
    train_inputs = train_data[:, :-1]
    train_outputs = train_data[:, -1]
    test_inputs = test_data[:, :-1]
    test_outputs = test_data[:, -1]

    # normalize inputs
    feature_mean = train_inputs.mean(axis=0)
    feature_std = train_inputs.std(axis=0)
    train_inputs = (train_inputs - feature_mean) / feature_std
    test_inputs = (test_inputs - feature_mean) / feature_std

    # init PSO 
    pso = PSO(
        swarm_size=25,
        alpha=0.5,
        beta=1.4,
        gamma=1.8,
        delta=0.6,
        epsilon=0.8,
    )

    # init ANN with PSO
    pso_nn = PSO_NN(4, 1, [4], pso, activation_function_bank=[Sigmoid,Tanh,ReLu])

    
    # train ANN
    pso_nn.train_pso(
        inputs=train_inputs, 
        exp_outputs=train_outputs, 
        n_epochs=30,
        n_informants=5, 
        train_activation_functions=True,
        activation_functions=[Sigmoid(), Id()], 
        box=False, 
        box_size=2
    )
    

    # try test dataset
    predictions = np.asarray(pso_nn.test_ann(test_inputs)).reshape(-1)

    # if prediction is greater than 0.5, it is 1, else it is 0
    predicted_labels = (predictions >= 0.5).astype(float)
    for i in range(len(test_outputs)):
        print(f"real: {test_outputs[i]}, predicted: {predicted_labels[i]}, is correct: {predicted_labels[i] == test_outputs[i]}")
    
    # accuracy of the ANN
    accuracy = np.mean(predicted_labels == test_outputs)

    print(f"Test accuracy: {accuracy:.3f}")

    # activation functions of the trained ANN
    print(f"Activation functions : {[str(act_func) for act_func in pso_nn.activation_functions]}")
    