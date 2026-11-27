package com.neuralnetwork.activation.adapter;

/**
 * Implémentation historique d'une sigmoïde paramétrée (pente configurable)
 * respectant l'ancienne interface {@link LegacyActivation}.
 */
public class LegacyScaledSigmoid implements LegacyActivation {

    @Override
    public double computeActivation(double value, double[] parameters) {
        double gain = (parameters != null && parameters.length > 0) ? parameters[0] : 1.0;
        return 1.0 / (1.0 + Math.exp(-gain * value));
    }
}

