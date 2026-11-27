package com.neuralnetwork.builder;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.activation.ReLUActivation;
import com.neuralnetwork.activation.SigmoidActivation;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidArchitectureException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NeuralNetworkBuilderTest {

    @Test
    void shouldBuild352ReferenceNetworkWith25Connections() {
        NeuralNetwork network = new NeuralNetworkBuilder()
                .withId("network-3-5-2")
                .withWeightSupplier(() -> 0.5)
                .addInputLayer(3)
                .addHiddenLayer(5, new ReLUActivation())
                .addOutputLayer(2, new IdentityActivation())
                .build();

        assertEquals("network-3-5-2", network.getId());
        assertEquals(3, network.getLayers().size());
        // 3 + 5 + 2 = 10 neurones
        assertEquals(10, network.getTotalNeurons());
        // 3 * 5 + 5 * 2 = 15 + 10 = 25 connexions
        assertEquals(25, network.getTotalConnections());
        assertTrue(network.isConnected());

        double[] output = network.propagateForward(new double[]{1.0, 2.0, 3.0});
        assertEquals(2, output.length);
        // Chaque neurone caché reçoit (1+2+3)*0.5 = 3.0, ReLU(3.0) = 3.0
        // Chaque neurone de sortie reçoit 5 * (3.0 * 0.5) = 7.5
        assertEquals(7.5, output[0], 1e-9);
        assertEquals(7.5, output[1], 1e-9);
    }

    @Test
    void shouldSupportMultipleHiddenLayers() {
        NeuralNetwork network = new NeuralNetworkBuilder()
                .addInputLayer(2)
                .addHiddenLayer(4, new SigmoidActivation())
                .addHiddenLayer(3, new ReLUActivation())
                .addOutputLayer(1, new SigmoidActivation())
                .build();

        assertEquals(4, network.getLayers().size());
        assertEquals(10, network.getTotalNeurons());
        // 2*4 + 4*3 + 3*1 = 8 + 12 + 3 = 23 connexions
        assertEquals(23, network.getTotalConnections());
    }

    @Test
    void shouldEnforceBuilderStructuralRules() {
        assertThrows(InvalidArchitectureException.class, () ->
                new NeuralNetworkBuilder().addHiddenLayer(3, new ReLUActivation()));

        assertThrows(InvalidArchitectureException.class, () ->
                new NeuralNetworkBuilder().addInputLayer(2).build());

        assertThrows(InvalidArchitectureException.class, () ->
                new NeuralNetworkBuilder()
                        .addInputLayer(2)
                        .addOutputLayer(1, new IdentityActivation())
                        .addHiddenLayer(2, new ReLUActivation()));
    }
}

