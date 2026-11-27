package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.OutputLayer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NeuralNetworkDomainTest {

    @Test
    void shouldBuildConnectAndPropagateForward() {
        InputLayer input = new InputLayer("input");
        input.addNeuron(new Neuron("i1", 0.0));
        input.addNeuron(new Neuron("i2", 0.0));

        HiddenLayer hidden = new HiddenLayer("hidden-1");
        hidden.addNeuron(new Neuron("h1", 0.1));
        hidden.addNeuron(new Neuron("h2", 0.2));

        OutputLayer output = new OutputLayer("output");
        output.addNeuron(new Neuron("o1", 0.5));

        NeuralNetwork network = new NeuralNetwork("net-1");
        network.addLayer(input);
        network.addLayer(hidden);
        network.addLayer(output);
        network.connectLayers(() -> 0.5);

        assertEquals(3, network.getLayers().size());
        assertEquals(5, network.getTotalNeurons());
        // 2*2 + 2*1 = 6 connexions
        assertEquals(6, network.getTotalConnections());

        double[] result = network.propagateForward(new double[]{1.0, 2.0});
        // h1 = (1*0.5 + 2*0.5) + 0.1 = 1.6
        // h2 = (1*0.5 + 2*0.5) + 0.2 = 1.7
        // o1 = (1.6*0.5 + 1.7*0.5) + 0.5 = 0.8 + 0.85 + 0.5 = 2.15
        assertEquals(1, result.length);
        assertEquals(2.15, result[0], 1e-9);
    }

    @Test
    void shouldEnforceLayerOrderingRules() {
        NeuralNetwork network = new NeuralNetwork();
        HiddenLayer hidden = new HiddenLayer("h");
        hidden.addNeuron(new Neuron("h1", 0.0));

        assertThrows(InvalidArchitectureException.class, () -> network.addLayer(hidden));

        InputLayer input = new InputLayer("in");
        input.addNeuron(new Neuron("i1", 0.0));
        network.addLayer(input);

        OutputLayer output = new OutputLayer("out");
        output.addNeuron(new Neuron("o1", 0.0));
        network.addLayer(output);

        HiddenLayer lateHidden = new HiddenLayer("h-late");
        lateHidden.addNeuron(new Neuron("hl1", 0.0));
        assertThrows(InvalidArchitectureException.class, () -> network.addLayer(lateHidden));
    }

    @Test
    void shouldValidateInputDimensions() {
        InputLayer input = new InputLayer("in");
        input.addNeuron(new Neuron("i1", 0.0));
        input.addNeuron(new Neuron("i2", 0.0));

        OutputLayer output = new OutputLayer("out");
        output.addNeuron(new Neuron("o1", 0.0));

        NeuralNetwork network = new NeuralNetwork();
        network.addLayer(input);
        network.addLayer(output);
        network.connectLayers();

        assertThrows(InvalidArchitectureException.class, () -> network.propagateForward(new double[]{1.0}));
        assertThrows(InvalidArchitectureException.class, () -> network.propagateForward(null));
    }

    @Test
    void shouldRejectDoubleConnectionBetweenSameLayers() {
        InputLayer input = new InputLayer("in");
        input.addNeuron(new Neuron("i1", 0.0));

        OutputLayer output = new OutputLayer("out");
        output.addNeuron(new Neuron("o1", 0.0));

        NeuralNetwork network = new NeuralNetwork();
        network.addLayer(input);
        network.addLayer(output);
        network.connectLayers(() -> 0.5);

        // Tenter une double connexion doit être rejetée
        assertThrows(InvalidArchitectureException.class, () -> network.connectLayers(() -> 0.5));
    }

    @Test
    void shouldCountConnectionsCorrectlyFor352Architecture() {
        // Réseau 3-5-2 : 3*5 + 5*2 = 15 + 10 = 25 connexions
        InputLayer input = new InputLayer("in");
        for (int i = 0; i < 3; i++) input.addNeuron(new Neuron("i" + i, 0.0));

        HiddenLayer hidden = new HiddenLayer("h1");
        for (int i = 0; i < 5; i++) hidden.addNeuron(new Neuron("h" + i, 0.0));

        OutputLayer output = new OutputLayer("out");
        for (int i = 0; i < 2; i++) output.addNeuron(new Neuron("o" + i, 0.0));

        NeuralNetwork network = new NeuralNetwork("net-3-5-2");
        network.addLayer(input);
        network.addLayer(hidden);
        network.addLayer(output);
        network.connectLayers(() -> 0.5);

        assertEquals(25, network.getTotalConnections());
        assertEquals(10, network.getTotalNeurons());
    }

    @Test
    void shouldRejectInvalidNetworkId() {
        assertThrows(InvalidArchitectureException.class, () -> new NeuralNetwork(""));
        assertThrows(InvalidArchitectureException.class, () -> new NeuralNetwork(null));
    }
}

