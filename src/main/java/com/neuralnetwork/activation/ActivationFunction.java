package com.neuralnetwork.activation;

/**
 * Interface Strategy représentant une fonction d'activation d'un neurone ou d'une couche.
 * <p>
 * Permet d'encapsuler différentes fonctions mathématiques et de les échanger
 * dynamiquement sans modifier la classe {@link com.neuralnetwork.core.Neuron}.
 * </p>
 */
public interface ActivationFunction {

    /**
     * Calcule la valeur activée pour une somme pondérée scalaire {@code x}.
     *
     * @param x somme pondérée en entrée
     * @return sortie activée
     */
    double activate(double x);

    /**
     * Calcule la dérivée de la fonction d'activation au point {@code x} (pré-activation).
     *
     * @param x somme pondérée en entrée
     * @return valeur de la dérivée {@code f'(x)}
     */
    double derivative(double x);

    /**
     * Indique si cette fonction opère sur l'ensemble du vecteur de sortie d'une couche
     * (cas de {@link SoftmaxActivation}) plutôt que neurone par neurone.
     *
     * @return {@code true} si la fonction est vectorielle, {@code false} sinon
     */
    default boolean isVectorFunction() {
        return false;
    }

    /**
     * Applique la fonction d'activation à l'ensemble des sommes pondérées d'une couche.
     * Par défaut, applique {@link #activate(double)} indépendamment à chaque élément.
     *
     * @param inputs vecteur des sommes pondérées de la couche
     * @return vecteur des sorties activées
     */
    default double[] activateLayer(double[] inputs) {
        if (inputs == null) {
            throw new IllegalArgumentException("Le vecteur d'entrée ne peut pas être null.");
        }
        double[] outputs = new double[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            outputs[i] = activate(inputs[i]);
        }
        return outputs;
    }
}

