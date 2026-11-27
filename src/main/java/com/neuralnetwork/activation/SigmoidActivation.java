package com.neuralnetwork.activation;

/**
 * Fonction d'activation Sigmoïde : {@code f(x) = 1 / (1 + e^(-x))}.
 */
public class SigmoidActivation implements ActivationFunction {

    @Override
    public double activate(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public double derivative(double x) {
        double s = activate(x);
        return s * (1.0 - s);
    }
}

