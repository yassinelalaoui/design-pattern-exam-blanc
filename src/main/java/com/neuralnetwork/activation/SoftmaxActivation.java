package com.neuralnetwork.activation;

/**
 * Fonction d'activation Softmax permettant de normaliser un vecteur de scores
 * en une distribution de probabilités dont la somme vaut 1.
 * <p>
 * Utilise le décalage par le maximum ({@code x_i - max(x)}) pour garantir la stabilité numérique.
 * </p>
 */
public class SoftmaxActivation implements ActivationFunction {

    @Override
    public boolean isVectorFunction() {
        return true;
    }

    @Override
    public double activate(double x) {
        throw new UnsupportedOperationException(
                "Softmax est une fonction vectorielle : utilisez activateLayer(double[]) au niveau de la couche.");
    }

    @Override
    public double derivative(double x) {
        throw new UnsupportedOperationException(
                "La dérivée de Softmax est vectorielle (matrice jacobienne) et gérée avec la perte Cross-Entropy.");
    }

    @Override
    public double[] activateLayer(double[] inputs) {
        if (inputs == null || inputs.length == 0) {
            throw new IllegalArgumentException("Le vecteur d'entrée de Softmax ne peut pas être null ou vide.");
        }

        double max = inputs[0];
        for (int i = 1; i < inputs.length; i++) {
            if (inputs[i] > max) {
                max = inputs[i];
            }
        }

        double[] expValues = new double[inputs.length];
        double sum = 0.0;
        for (int i = 0; i < inputs.length; i++) {
            expValues[i] = Math.exp(inputs[i] - max);
            sum += expValues[i];
        }

        double[] probabilities = new double[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            probabilities[i] = expValues[i] / sum;
        }
        return probabilities;
    }
}

