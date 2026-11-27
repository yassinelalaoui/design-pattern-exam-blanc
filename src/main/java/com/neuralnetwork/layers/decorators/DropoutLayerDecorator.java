package com.neuralnetwork.layers.decorators;

import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.Layer;

import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * Décorateur implémentant la régularisation par Dropout (Inverted Dropout).
 * <p>
 * Pendant l'entraînement ({@code trainingMode == true}), chaque neurone est désactivé
 * aléatoirement avec la probabilité {@code dropoutRate}, et les neurones conservés sont
 * mis à l'échelle par {@code 1 / (1 - dropoutRate)}.
 * Hors entraînement (prédiction normale), aucun neurone n'est désactivé.
 * </p>
 */
public class DropoutLayerDecorator extends LayerDecorator {

    private final double dropoutRate;
    private final Random random;
    private boolean trainingMode;

    public DropoutLayerDecorator(Layer wrappedLayer, double dropoutRate) {
        this(wrappedLayer, dropoutRate, new Random(), false);
    }

    public DropoutLayerDecorator(Layer wrappedLayer, double dropoutRate, long seed) {
        this(wrappedLayer, dropoutRate, new Random(seed), false);
    }

    public DropoutLayerDecorator(Layer wrappedLayer, double dropoutRate, Random random, boolean trainingMode) {
        super(wrappedLayer);
        if (Double.isNaN(dropoutRate) || dropoutRate < 0.0 || dropoutRate >= 1.0) {
            throw new IllegalArgumentException(
                    "Le taux de dropout doit être compris dans [0, 1[, reçu : " + dropoutRate);
        }
        this.dropoutRate = dropoutRate;
        this.random = Objects.requireNonNull(random, "Le générateur aléatoire ne peut pas être null.");
        this.trainingMode = trainingMode;
    }

    @Override
    public double[] forward(double[] inputs) {
        double[] outputs = wrappedLayer.forward(inputs);
        if (!trainingMode || dropoutRate == 0.0) {
            return outputs;
        }

        double scale = 1.0 / (1.0 - dropoutRate);
        double[] dropped = new double[outputs.length];
        List<Neuron> layerNeurons = getNeurons();
        for (int i = 0; i < outputs.length; i++) {
            if (random.nextDouble() < dropoutRate) {
                dropped[i] = 0.0;
            } else {
                dropped[i] = outputs[i] * scale;
            }
            layerNeurons.get(i).setOutput(dropped[i]);
        }
        return dropped;
    }

    @Override
    public void setTrainingMode(boolean trainingMode) {
        this.trainingMode = trainingMode;
        super.setTrainingMode(trainingMode);
    }

    public boolean isTrainingMode() {
        return trainingMode;
    }

    public double getDropoutRate() {
        return dropoutRate;
    }
}

