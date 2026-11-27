package com.neuralnetwork.layers.decorators;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.Layer;
import com.neuralnetwork.layers.OutputLayer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LayerDecoratorTest {

    private HiddenLayer createConnectedHiddenLayer(double[] inputValues) {
        InputLayer input = new InputLayer("in");
        Neuron i1 = new Neuron("i1", 0.0);
        input.addNeuron(i1);
        i1.setOutput(inputValues[0]);

        HiddenLayer hidden = new HiddenLayer("hidden");
        Neuron h1 = new Neuron("h1", 1.0, new IdentityActivation());
        Neuron h2 = new Neuron("h2", 3.0, new IdentityActivation());
        Neuron h3 = new Neuron("h3", 5.0, new IdentityActivation());
        hidden.addNeuron(h1);
        hidden.addNeuron(h2);
        hidden.addNeuron(h3);

        for (Neuron target : hidden.getNeurons()) {
            Connection conn = new Connection(i1, target, 0.0);
            i1.addOutgoingConnection(conn);
            target.addIncomingConnection(conn);
        }
        return hidden;
    }

    @Test
    void shouldNormalizeLayerOutputsWithZeroMeanAndUnitVariance() {
        HiddenLayer hidden = createConnectedHiddenLayer(new double[]{0.0});
        // Sorties brutes : [1.0, 3.0, 5.0] -> moyenne = 3.0, variance = 8/3, std = sqrt(8/3)
        Layer normalized = new NormalizationLayerDecorator(hidden);

        double[] outputs = normalized.forward(new double[]{0.0});
        assertEquals(3, outputs.length);
        double mean = (outputs[0] + outputs[1] + outputs[2]) / 3.0;
        assertEquals(0.0, mean, 1e-6);
        assertEquals(0.0, outputs[1], 1e-6);
        assertTrue(outputs[0] < 0.0 && outputs[2] > 0.0);
        assertEquals(outputs[0], normalized.getNeurons().get(0).getOutput(), 1e-9);
    }

    @Test
    void shouldApplyDropoutOnlyInTrainingModeAndNotDuringPrediction() {
        HiddenLayer hidden = createConnectedHiddenLayer(new double[]{0.0});
        DropoutLayerDecorator dropout = new DropoutLayerDecorator(hidden, 0.5, 42L);

        // Hors entraînement : comportement original conservé
        dropout.setTrainingMode(false);
        double[] inferenceOutputs = dropout.forward(new double[]{0.0});
        assertArrayEquals(new double[]{1.0, 3.0, 5.0}, inferenceOutputs, 1e-9);

        // Pendant l'entraînement : certains neurones désactivés à 0, d'autres mis à l'échelle par 1/(1-0.5)=2
        dropout.setTrainingMode(true);
        double[] trainingOutputs = dropout.forward(new double[]{0.0});
        boolean hasZero = false;
        boolean hasScaled = false;
        double[] raw = {1.0, 3.0, 5.0};
        for (int i = 0; i < trainingOutputs.length; i++) {
            if (trainingOutputs[i] == 0.0) {
                hasZero = true;
            } else {
                assertEquals(raw[i] * 2.0, trainingOutputs[i], 1e-9);
                hasScaled = true;
            }
        }
        assertTrue(hasZero || hasScaled);
    }

    @Test
    void shouldStackMultipleDecoratorsInsideNeuralNetwork() {
        InputLayer input = new InputLayer("in");
        input.addNeuron(new Neuron("i1", 0.0));

        HiddenLayer baseHidden = new HiddenLayer("h1");
        baseHidden.addNeuron(new Neuron("h1-n1", 1.0, new IdentityActivation()));
        baseHidden.addNeuron(new Neuron("h1-n2", 3.0, new IdentityActivation()));

        // Empilement : Dropout(Normalization(HiddenLayer))
        Layer decoratedHidden = new DropoutLayerDecorator(
                new NormalizationLayerDecorator(baseHidden), 0.5, 7L);

        OutputLayer output = new OutputLayer("out");
        output.addNeuron(new Neuron("o1", 0.0, new IdentityActivation()));

        NeuralNetwork network = new NeuralNetwork("decorated-net");
        network.addLayer(input);
        network.addLayer(decoratedHidden);
        network.addLayer(output);
        network.connectLayers(() -> 1.0);

        network.train(new double[][]{{1.0}}, new double[][]{{0.0}}, 2, 0.1);
        assertEquals("Trained", network.getStateName());
        assertFalse(((DropoutLayerDecorator) decoratedHidden).isTrainingMode());

        // En prédiction, Dropout est inactif mais Normalization reste actif :
        // les 2 neurones cachés restent normalisés (moyenne nulle, somme = 0.0)
        double[] prediction = network.predict(new double[]{1.0});
        assertEquals(1, prediction.length);
        assertTrue(Double.isFinite(prediction[0]));
        double hiddenSum = decoratedHidden.getNeurons().get(0).getOutput()
                + decoratedHidden.getNeurons().get(1).getOutput();
        assertEquals(0.0, hiddenSum, 1e-6);
    }

    @Test
    void shouldRejectInvalidDropoutRate() {
        HiddenLayer hidden = new HiddenLayer("h");
        assertThrows(IllegalArgumentException.class, () -> new DropoutLayerDecorator(hidden, -0.1));
        assertThrows(IllegalArgumentException.class, () -> new DropoutLayerDecorator(hidden, 1.0));
    }
}

