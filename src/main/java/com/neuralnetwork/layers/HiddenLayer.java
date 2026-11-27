package com.neuralnetwork.layers;

import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.exceptions.InvalidArchitectureException;

/**
 * Couche cachée du réseau de neurones.
 * <p>
 * Chaque neurone calcule sa somme pondérée à partir des sorties de la couche précédente
 * et applique sa fonction d'activation.
 * </p>
 */
public class HiddenLayer extends Layer {

    public HiddenLayer(String id) {
        super(id);
    }

    @Override
    public double[] forward(double[] inputs) {
        if (inputs == null) {
            throw new InvalidArchitectureException("Le vecteur d'entrée de la couche cachée ne peut pas être null.");
        }
        if (neurons.isEmpty()) {
            throw new InvalidArchitectureException("La couche cachée '" + getId() + "' ne contient aucun neurone.");
        }

        double[] outputs = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            Neuron neuron = neurons.get(i);
            outputs[i] = neuron.computeOutput();
        }
        return outputs;
    }
}

