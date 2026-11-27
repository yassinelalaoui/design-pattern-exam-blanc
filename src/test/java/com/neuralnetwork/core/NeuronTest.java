package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NeuronTest {

    @Test
    void shouldComputeWeightedSumWithBiasAccurately() {
        Neuron x1 = new Neuron("x1", 0.0);
        Neuron x2 = new Neuron("x2", 0.0);
        x1.setOutput(2.0);
        x2.setOutput(3.0);

        Neuron target = new Neuron("h1", 0.5);
        Connection c1 = new Connection(x1, target, 0.4);
        Connection c2 = new Connection(x2, target, 0.8);
        target.addIncomingConnection(c1);
        target.addIncomingConnection(c2);

        double sum = target.computeWeightedSum();
        // S = (2.0 * 0.4) + (3.0 * 0.8) + 0.5 = 0.8 + 2.4 + 0.5 = 3.7
        assertEquals(3.7, sum, 1e-9);
        assertEquals(3.7, target.computeOutput(), 1e-9);
    }

    @Test
    void shouldRejectInvalidNeuronIdOrBias() {
        assertThrows(InvalidArchitectureException.class, () -> new Neuron("", 0.0));
        assertThrows(InvalidArchitectureException.class, () -> new Neuron("n1", Double.NaN));
    }
}

