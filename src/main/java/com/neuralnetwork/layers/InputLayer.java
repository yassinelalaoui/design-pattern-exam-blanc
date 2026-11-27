package com.neuralnetwork.layers;

import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.exceptions.InvalidArchitectureException;

/**
 * Couche d'entrée du réseau de neurones.
 * <p>
 * Reçoit directement les valeurs du vecteur d'entrée et les affecte aux sorties
 * de ses neurones sans transformation non linéaire.
 * </p>
 */
public class InputLayer extends Layer {

    public InputLayer(String id) {
        super(id);
    }

    @Override
    public double[] forward(double[] inputs) {
        if (inputs == null) {
            throw new InvalidArchitectureException("Le vecteur d'entrée ne peut pas être null.");
        }
        if (neurons.isEmpty()) {
            throw new InvalidArchitectureException("La couche d'entrée ne contient aucun neurone.");
        }
        if (inputs.length != neurons.size()) {
            throw new InvalidArchitectureException(
                    "Dimension d'entrée invalide : attendu " + neurons.size() + ", reçu " + inputs.length);
        }

        double[] outputs = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            Neuron neuron = neurons.get(i);
            neuron.setOutput(inputs[i]);
            outputs[i] = inputs[i];
        }
        return outputs;
    }
}

