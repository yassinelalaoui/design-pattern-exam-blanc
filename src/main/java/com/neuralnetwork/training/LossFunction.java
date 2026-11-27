package com.neuralnetwork.training;

/**
 * Interface représentant une fonction de perte (Loss Function) utilisée pour
 * mesurer l'erreur entre les prédictions du réseau et les valeurs cibles.
 */
public interface LossFunction {

    /**
     * Calcule la valeur scalaire de la perte pour un échantillon.
     */
    double computeLoss(double[] predicted, double[] target);

    /**
     * Calcule le gradient de la perte par rapport aux sorties prédites.
     */
    double[] computeOutputGradient(double[] predicted, double[] target);
}

