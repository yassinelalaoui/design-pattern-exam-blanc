package com.neuralnetwork.layers;

import com.neuralnetwork.activation.ActivationFunction;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.exceptions.InvalidArchitectureException;

/**
 * Couche de sortie du réseau de neurones.
 * <p>
 * Produit le vecteur final des prédictions du réseau et supporte les fonctions
 * d'activation vectorielles (telles que {@link com.neuralnetwork.activation.SoftmaxActivation})
 * appliquées globalement sur l'ensemble des neurones de la couche.
 * </p>
 */
public class OutputLayer extends Layer {

    private ActivationFunction vectorActivation;

    public OutputLayer(String id) {
        this(id, null);
    }

    public OutputLayer(String id, ActivationFunction vectorActivation) {
        super(id);
        this.vectorActivation = vectorActivation;
    }

    @Override
    public double[] forward(double[] inputs) {
        if (inputs == null) {
            throw new InvalidArchitectureException("Le vecteur d'entrée de la couche de sortie ne peut pas être null.");
        }
        if (neurons.isEmpty()) {
            throw new InvalidArchitectureException("La couche de sortie '" + getId() + "' ne contient aucun neurone.");
        }

        if (vectorActivation != null && vectorActivation.isVectorFunction()) {
            double[] weightedSums = new double[neurons.size()];
            for (int i = 0; i < neurons.size(); i++) {
                weightedSums[i] = neurons.get(i).computeWeightedSum();
            }
            double[] activated = vectorActivation.activateLayer(weightedSums);
            for (int i = 0; i < neurons.size(); i++) {
                neurons.get(i).setOutput(activated[i]);
            }
            return activated;
        }

        double[] outputs = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            outputs[i] = neurons.get(i).computeOutput();
        }
        return outputs;
    }

    public ActivationFunction getVectorActivation() {
        return vectorActivation;
    }

    public void setVectorActivation(ActivationFunction vectorActivation) {
        this.vectorActivation = vectorActivation;
    }
}
