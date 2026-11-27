package com.neuralnetwork.layers.decorators;

import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.Layer;

import java.util.List;

/**
 * Décorateur appliquant une normalisation Z-score (centrage-réduction) aux sorties
 * de la couche encapsulée :
 * {@code y_norm = (y - moyenne) / sqrt(variance + epsilon)}.
 * <p>
 * Met également à jour les sorties des neurones afin que les couches suivantes
 * consomment les valeurs normalisées.
 * </p>
 */
public class NormalizationLayerDecorator extends LayerDecorator {

    private final double epsilon;

    public NormalizationLayerDecorator(Layer wrappedLayer) {
        this(wrappedLayer, 1e-8);
    }

    public NormalizationLayerDecorator(Layer wrappedLayer, double epsilon) {
        super(wrappedLayer);
        if (epsilon <= 0.0 || Double.isNaN(epsilon)) {
            throw new IllegalArgumentException("Epsilon doit être strictement positif.");
        }
        this.epsilon = epsilon;
    }

    @Override
    public double[] forward(double[] inputs) {
        double[] outputs = wrappedLayer.forward(inputs);
        if (outputs.length == 0) {
            return outputs;
        }

        double mean = 0.0;
        for (double v : outputs) {
            mean += v;
        }
        mean /= outputs.length;

        double variance = 0.0;
        for (double v : outputs) {
            double diff = v - mean;
            variance += diff * diff;
        }
        variance /= outputs.length;

        double stdDev = Math.sqrt(variance + epsilon);
        double[] normalized = new double[outputs.length];
        List<Neuron> layerNeurons = getNeurons();
        for (int i = 0; i < outputs.length; i++) {
            normalized[i] = (outputs[i] - mean) / stdDev;
            layerNeurons.get(i).setOutput(normalized[i]);
        }
        return normalized;
    }

    public double getEpsilon() {
        return epsilon;
    }
}

