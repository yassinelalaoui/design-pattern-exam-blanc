package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ConnectionTest {

    @Test
    void shouldCreateValidConnectionWithWeightInRange() {
        Neuron source = new Neuron("n1", 0.0);
        Neuron target = new Neuron("n2", 0.0);

        Connection connection = new Connection(source, target, 0.75);

        assertEquals(source, connection.getSource());
        assertEquals(target, connection.getTarget());
        assertEquals(0.75, connection.getWeight(), 1e-9);
    }

    @Test
    void shouldRejectInitialWeightOutsideZeroToOne() {
        Neuron source = new Neuron("n1", 0.0);
        Neuron target = new Neuron("n2", 0.0);

        assertThrows(InvalidArchitectureException.class, () -> new Connection(source, target, -0.1));
        assertThrows(InvalidArchitectureException.class, () -> new Connection(source, target, 1.1));
        assertThrows(InvalidArchitectureException.class, () -> new Connection(source, target, Double.NaN));
    }

    @Test
    void shouldRejectSelfConnection() {
        Neuron neuron = new Neuron("n1", 0.0);
        assertThrows(InvalidArchitectureException.class, () -> new Connection(neuron, neuron, 0.5));
    }

    @Test
    void shouldAllowWeightUpdateDuringTraining() {
        Neuron source = new Neuron("n1", 0.0);
        Neuron target = new Neuron("n2", 0.0);
        Connection connection = new Connection(source, target, 0.5);

        connection.setWeight(-1.25);
        assertEquals(-1.25, connection.getWeight(), 1e-9);
    }
}

