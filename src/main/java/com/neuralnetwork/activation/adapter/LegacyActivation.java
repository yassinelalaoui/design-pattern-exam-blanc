package com.neuralnetwork.activation.adapter;

/**
 * Ancienne interface historique de fonction d'activation dont la signature
 * est incompatible avec {@link com.neuralnetwork.activation.ActivationFunction}.
 */
public interface LegacyActivation {

    /**
     * Calcule l'activation selon l'ancien contrat historique.
     *
     * @param value      valeur d'entrée
     * @param parameters paramètres optionnels de configuration (ex. pente, facteur d'échelle)
     * @return valeur activée
     */
    double computeActivation(double value, double[] parameters);
}

