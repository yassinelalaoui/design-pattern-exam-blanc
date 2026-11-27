package com.neuralnetwork.core;

import com.neuralnetwork.activation.SigmoidActivation;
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
    void shouldApplyActivationFunctionOnComputeOutput() {
        Neuron source = new Neuron("s1", 0.0);
        source.setOutput(1.0);

        // bias = 0 → weighted sum = 1*1.0 + 0 = 1.0 → sigmoid(1.0) ≈ 0.7310...
        Neuron neuron = new Neuron("h1", 0.0, new SigmoidActivation());
        Connection conn = new Connection(source, neuron, 1.0);
        neuron.addIncomingConnection(conn);

        double output = neuron.computeOutput();
        double expected = 1.0 / (1.0 + Math.exp(-1.0));
        assertEquals(expected, output, 1e-9);
        assertEquals(expected, neuron.getOutput(), 1e-9);
        assertEquals(1.0, neuron.getWeightedSum(), 1e-9);
    }

    @Test
    void shouldRejectInvalidNeuronIdOrBias() {
        assertThrows(InvalidArchitectureException.class, () -> new Neuron("", 0.0));
        assertThrows(InvalidArchitectureException.class, () -> new Neuron("n1", Double.NaN));
        assertThrows(InvalidArchitectureException.class, () -> new Neuron("n1", Double.POSITIVE_INFINITY));
    }

    @Test
    void shouldRejectIncomingConnectionWithWrongTarget() {
        Neuron a = new Neuron("a", 0.0);
        Neuron b = new Neuron("b", 0.0);
        Neuron c = new Neuron("c", 0.0);
        Connection conn = new Connection(a, b, 0.5); // target is b, not c

        assertThrows(InvalidArchitectureException.class, () -> c.addIncomingConnection(conn));
    }

    @Test
    void shouldStoreDeltaAndOutputValues() {
        Neuron neuron = new Neuron("n1", 0.0);
        neuron.setOutput(0.75);
        neuron.setDelta(-0.25);

        assertEquals(0.75, neuron.getOutput(), 1e-9);
        assertEquals(-0.25, neuron.getDelta(), 1e-9);
    }

    @Test
    void shouldNotAddDuplicateIncomingConnection() {
        Neuron source = new Neuron("s", 0.0);
        Neuron target = new Neuron("t", 0.0);
        Connection conn = new Connection(source, target, 0.5);

        target.addIncomingConnection(conn);
        target.addIncomingConnection(conn); // duplicate — should be ignored

        assertEquals(1, target.getIncomingConnections().size());
    }
}

