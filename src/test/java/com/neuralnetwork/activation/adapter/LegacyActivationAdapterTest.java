package com.neuralnetwork.activation.adapter;

import com.neuralnetwork.activation.ActivationFunction;
import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.Neuron;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LegacyActivationAdapterTest {

    @Test
    void shouldAdaptLegacyActivationToActivationFunction() {
        LegacyActivation legacy = new LegacyScaledSigmoid();
        ActivationFunction adapted = new LegacyActivationAdapter(legacy, 2.0);

        // f(0) = 1 / (1 + e^0) = 0.5
        assertEquals(0.5, adapted.activate(0.0), 1e-9);
        // f(1) = 1 / (1 + e^-2)
        double expected = 1.0 / (1.0 + Math.exp(-2.0));
        assertEquals(expected, adapted.activate(1.0), 1e-9);
        // Dérivée au point 0 avec gain=2 : 2 * 0.5 * 0.5 = 0.5
        assertEquals(0.5, adapted.derivative(0.0), 1e-5);
    }

    @Test
    void shouldWorkInsideNeuronWithoutModifyingNeuron() {
        Neuron input = new Neuron("i1", 0.0);
        input.setOutput(1.0);

        ActivationFunction adapted = new LegacyActivationAdapter(new LegacyScaledSigmoid(), 2.0);
        Neuron hidden = new Neuron("h1", 0.0, adapted);
        hidden.addIncomingConnection(new Connection(input, hidden, 1.0));

        double expected = 1.0 / (1.0 + Math.exp(-2.0));
        assertEquals(expected, hidden.computeOutput(), 1e-9);
    }
}

