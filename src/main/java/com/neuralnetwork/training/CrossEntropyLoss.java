package com.neuralnetwork.training;

import com.neuralnetwork.exceptions.InvalidArchitectureException;

/**
 * Entropie croisée (Cross-Entropy Loss) adaptée aux sorties probabilistes (Softmax) :
 * {@code L = - Σ y_true * log(max(y_pred, eps))}.
 */
public class CrossEntropyLoss implements LossFunction {

    private static final double EPSILON = 1e-15;

    @Override
    public double computeLoss(double[] predicted, double[] target) {
        if (predicted == null || target == null || predicted.length != target.length || predicted.length == 0) {
            throw new InvalidArchitectureException("Dimensions incompatibles entre prédiction et cible.");
        }
        double loss = 0.0;
        for (int i = 0; i < predicted.length; i++) {
            double p = Math.max(predicted[i], EPSILON);
            loss -= target[i] * Math.log(p);
        }
        return loss;
    }

    @Override
    public double[] computeOutputGradient(double[] predicted, double[] target) {
        if (predicted == null || target == null || predicted.length != target.length || predicted.length == 0) {
            throw new InvalidArchitectureException("Dimensions incompatibles entre prédiction et cible.");
        }
        double[] grad = new double[predicted.length];
        for (int i = 0; i < predicted.length; i++) {
            // Pour Softmax + Cross-Entropy, le gradient par rapport aux logits est directement (y_pred - y_true)
            grad[i] = predicted[i] - target[i];
        }
        return grad;
    }
}

