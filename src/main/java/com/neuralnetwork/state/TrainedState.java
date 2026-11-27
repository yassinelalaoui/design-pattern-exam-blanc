package com.neuralnetwork.state;

import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidNetworkStateException;
import com.neuralnetwork.layers.Layer;

import java.util.function.DoubleSupplier;

/**
 * État final du réseau après apprentissage ({@code Trained}).
 * <p>
 * Autorise {@code predict()} ainsi que le ré-entraînement ({@code fit()}/{@code train()}),
 * tout en interdisant les modifications structurelles.
 * </p>
 */
public class TrainedState implements NetworkState {

    @Override
    public String getStateName() {
        return "Trained";
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        throw new InvalidNetworkStateException(
                "Modification structurelle interdite : le réseau est déjà entraîné (Trained).");
    }

    @Override
    public void connectLayers(NeuralNetwork network, DoubleSupplier weightSupplier) {
        throw new InvalidNetworkStateException(
                "Connexion interdite : le réseau est déjà entraîné (Trained).");
    }

    @Override
    public void fit(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate) {
        // fit() configure les données d'entraînement puis déclenche la séquence d'entraînement
        // directement, sans repasser par le proxy AOP (redondant : fit() est déjà @RequireRole).
        network.configureTrainingData(inputs, targets);
        train(network, inputs, targets, epochs, learningRate);
    }

    @Override
    public void train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate) {
        network.validateReadyForTraining();
        network.setState(new TrainingState());
        try {
            network.performTraining(inputs, targets, epochs, learningRate);
            network.setState(new TrainedState());
        } catch (RuntimeException ex) {
            network.setState(new TrainedState());
            throw ex;
        }
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        return network.propagateForward(input);
    }
}

