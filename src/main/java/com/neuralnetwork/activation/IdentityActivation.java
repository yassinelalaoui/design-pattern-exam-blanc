package com.neuralnetwork.activation;

/**
 * Fonction d'activation Identité : {@code f(x) = x}.
 */
public class IdentityActivation implements ActivationFunction {

    @Override
    public double activate(double x) {
        return x;
    }

    @Override
    public double derivative(double x) {
        return 1.0;
    }
}

