package com.neuralnetwork.training;

import com.neuralnetwork.core.NeuralNetwork;

/**
 * Interface représentant un algorithme d'entraînement pour un {@link NeuralNetwork}.
 */
public interface Trainer {

    /**
     * Entraîne le réseau sur le jeu de données fourni et retourne la perte finale.
     */
    double train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate);
}

