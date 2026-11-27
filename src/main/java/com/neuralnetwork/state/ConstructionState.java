package com.neuralnetwork.state;

import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidNetworkStateException;
import com.neuralnetwork.layers.Layer;

import java.util.function.DoubleSupplier;

/**
 * État initial du réseau ({@code Construction}).
 * <p>
 * Autorise la modification structurelle (ajout de couches, connexion) et le lancement
 * de l'entraînement via {@code fit()} ou {@code train()}, mais interdit {@code predict()}.
 * </p>
 */
public class ConstructionState implements NetworkState {

    @Override
    public String getStateName() {
        return "Construction";
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        network.performAddLayer(layer);
    }

    @Override
    public void connectLayers(NeuralNetwork network, DoubleSupplier weightSupplier) {
        network.performConnectLayers(weightSupplier);
    }

    @Override
    public void fit(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate) {
        // fit() configure les données d'entraînement puis déclenche la séquence d'entraînement
        // directement, sans repasser par le proxy AOP (qui vérifierait le rôle sur train() — redondant
        // puisque fit() elle-même est déjà annotée @RequireRole).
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
            network.setState(new ConstructionState());
            throw ex;
        }
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new InvalidNetworkStateException(
                "Prédiction refusée : le réseau est en état Construction et doit d'abord être entraîné.");
    }
}

