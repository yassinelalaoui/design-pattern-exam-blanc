package com.neuralnetwork.activation;

/**
 * Fonction d'activation ReLU (Rectified Linear Unit) : {@code f(x) = max(0, x)}.
 */
public class ReLUActivation implements ActivationFunction {

    @Override
    public double activate(double x) {
        return Math.max(0.0, x);
    }

    @Override
    public double derivative(double x) {
        return x > 0.0 ? 1.0 : 0.0;
    }
}

