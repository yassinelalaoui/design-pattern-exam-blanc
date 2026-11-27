package com.neuralnetwork.layers;

import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.exceptions.InvalidArchitectureException;

/**
 * Couche de sortie du réseau de neurones.
 * <p>
 * Produit le vecteur final des prédictions du réseau.
 * </p>
 */
public class OutputLayer extends Layer {

    public OutputLayer(String id) {
        super(id);
    }

    @Override
    public double[] forward(double[] inputs) {
        if (inputs == null) {
            throw new InvalidArchitectureException("Le vecteur d'entrée de la couche de sortie ne peut pas être null.");
        }
        if (neurons.isEmpty()) {
            throw new InvalidArchitectureException("La couche de sortie '" + getId() + "' ne contient aucun neurone.");
        }

        double[] outputs = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            Neuron neuron = neurons.get(i);
            outputs[i] = neuron.computeOutput();
        }
        return outputs;
    }
}

