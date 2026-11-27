package com.neuralnetwork.training;

import com.neuralnetwork.exceptions.InvalidArchitectureException;

/**
 * Erreur quadratique moyenne (Mean Squared Error) :
 * {@code L = (1/n) * Σ (y_pred - y_true)^2}.
 */
public class MeanSquaredErrorLoss implements LossFunction {

    @Override
    public double computeLoss(double[] predicted, double[] target) {
        validateDimensions(predicted, target);
        double sum = 0.0;
        for (int i = 0; i < predicted.length; i++) {
            double diff = predicted[i] - target[i];
            sum += diff * diff;
        }
        return sum / predicted.length;
    }

    @Override
    public double[] computeOutputGradient(double[] predicted, double[] target) {
        validateDimensions(predicted, target);
        double[] grad = new double[predicted.length];
        double factor = 2.0 / predicted.length;
        for (int i = 0; i < predicted.length; i++) {
            grad[i] = factor * (predicted[i] - target[i]);
        }
        return grad;
    }

    private void validateDimensions(double[] predicted, double[] target) {
        if (predicted == null || target == null || predicted.length != target.length || predicted.length == 0) {
            throw new InvalidArchitectureException("Dimensions incompatibles entre prédiction et cible.");
        }
    }
}

