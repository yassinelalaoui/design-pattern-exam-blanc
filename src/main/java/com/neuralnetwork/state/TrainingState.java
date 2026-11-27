package com.neuralnetwork.state;

import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidNetworkStateException;
import com.neuralnetwork.layers.Layer;

import java.util.function.DoubleSupplier;

/**
 * État transitoire du réseau pendant l'apprentissage ({@code Training}).
 * <p>
 * Interdit les prédictions ainsi que toute modification structurelle du réseau.
 * </p>
 */
public class TrainingState implements NetworkState {

    @Override
    public String getStateName() {
        return "Training";
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        throw new InvalidNetworkStateException(
                "Modification structurelle interdite : le réseau est en cours d'entraînement (Training).");
    }

    @Override
    public void connectLayers(NeuralNetwork network, DoubleSupplier weightSupplier) {
        throw new InvalidNetworkStateException(
                "Connexion interdite : le réseau est en cours d'entraînement (Training).");
    }

    @Override
    public void fit(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate) {
        throw new InvalidNetworkStateException(
                "fit() interdit : un entraînement est déjà en cours (Training).");
    }

    @Override
    public void train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate) {
        throw new InvalidNetworkStateException(
                "train() interdit : un entraînement est déjà en cours (Training).");
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new InvalidNetworkStateException(
                "Prédiction refusée : le réseau est en cours d'entraînement (Training).");
    }
}

