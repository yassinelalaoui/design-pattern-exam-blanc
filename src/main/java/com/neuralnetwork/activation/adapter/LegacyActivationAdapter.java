package com.neuralnetwork.activation.adapter;

import com.neuralnetwork.activation.ActivationFunction;

import java.util.Objects;

/**
 * Adaptateur (Pattern Adapter) permettant d'utiliser une implémentation de
 * {@link LegacyActivation} de manière transparente via l'interface {@link ActivationFunction}.
 */
public class LegacyActivationAdapter implements ActivationFunction {

    private static final double EPSILON = 1e-6;

    private final LegacyActivation legacyActivation;
    private final double[] parameters;

    public LegacyActivationAdapter(LegacyActivation legacyActivation, double... parameters) {
        this.legacyActivation = Objects.requireNonNull(
                legacyActivation, "L'instance LegacyActivation ne peut pas être null.");
        this.parameters = parameters != null ? parameters.clone() : new double[0];
    }

    @Override
    public double activate(double x) {
        return legacyActivation.computeActivation(x, parameters);
    }

    @Override
    public double derivative(double x) {
        // Dérivée numérique centrée pour rester compatible avec toute fonction historique
        return (activate(x + EPSILON) - activate(x - EPSILON)) / (2.0 * EPSILON);
    }
}

