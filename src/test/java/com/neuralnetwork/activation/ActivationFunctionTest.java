package com.neuralnetwork.activation;

import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.OutputLayer;
import com.neuralnetwork.core.NeuralNetwork;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ActivationFunctionTest {

    @Test
    void shouldComputeSigmoidAndDerivativeAccurately() {
        SigmoidActivation sigmoid = new SigmoidActivation();
        assertEquals(0.5, sigmoid.activate(0.0), 1e-9);
        assertEquals(0.25, sigmoid.derivative(0.0), 1e-9);
        assertTrue(sigmoid.activate(5.0) > 0.99);
        assertTrue(sigmoid.activate(-5.0) < 0.01);
    }

    @Test
    void shouldComputeIdentityAndDerivativeAccurately() {
        IdentityActivation identity = new IdentityActivation();
        assertEquals(-3.5, identity.activate(-3.5), 1e-9);
        assertEquals(4.2, identity.activate(4.2), 1e-9);
        assertEquals(1.0, identity.derivative(42.0), 1e-9);
    }

    @Test
    void shouldComputeReLUAndDerivativeAccurately() {
        ReLUActivation relu = new ReLUActivation();
        assertEquals(0.0, relu.activate(-2.5), 1e-9);
        assertEquals(0.0, relu.activate(0.0), 1e-9);
        assertEquals(3.7, relu.activate(3.7), 1e-9);
        assertEquals(0.0, relu.derivative(-1.0), 1e-9);
        assertEquals(1.0, relu.derivative(2.0), 1e-9);
    }

    @Test
    void shouldComputeSoftmaxAsProbabilityDistribution() {
        SoftmaxActivation softmax = new SoftmaxActivation();
        assertTrue(softmax.isVectorFunction());
        assertThrows(UnsupportedOperationException.class, () -> softmax.activate(1.0));

        double[] probs = softmax.activateLayer(new double[]{1.0, 2.0, 3.0});
        assertEquals(3, probs.length);
        double sum = probs[0] + probs[1] + probs[2];
        assertEquals(1.0, sum, 1e-9);
        assertTrue(probs[2] > probs[1] && probs[1] > probs[0]);
    }

    @Test
    void shouldAllowDynamicStrategySwapOnNeuron() {
        Neuron input = new Neuron("i1", 0.0);
        input.setOutput(-2.0);

        Neuron neuron = new Neuron("n1", 0.0, new IdentityActivation());
        Connection conn = new Connection(input, neuron, 1.0);
        neuron.addIncomingConnection(conn);

        assertEquals(-2.0, neuron.computeOutput(), 1e-9);

        // Changement dynamique vers ReLU sans modifier Neuron
        neuron.setActivationFunction(new ReLUActivation());
        assertEquals(0.0, neuron.computeOutput(), 1e-9);

        // Changement dynamique vers Sigmoid
        neuron.setActivationFunction(new SigmoidActivation());
        assertEquals(1.0 / (1.0 + Math.exp(2.0)), neuron.computeOutput(), 1e-9);
    }

    @Test
    void shouldApplySoftmaxVectorActivationInOutputLayer() {
        InputLayer input = new InputLayer("in");
        input.addNeuron(new Neuron("i1", 0.0));

        OutputLayer output = new OutputLayer("out", new SoftmaxActivation());
        output.addNeuron(new Neuron("o1", 0.0));
        output.addNeuron(new Neuron("o2", 1.0));

        NeuralNetwork network = new NeuralNetwork("softmax-net");
        network.addLayer(input);
        network.addLayer(output);
        network.connectLayers(() -> 1.0);

        double[] result = network.propagateForward(new double[]{1.0});
        // Sommes pondérées : o1 = 1.0, o2 = 2.0 -> Softmax([1, 2])
        assertEquals(1.0, result[0] + result[1], 1e-9);
        assertEquals(Math.exp(1.0) / (Math.exp(1.0) + Math.exp(2.0)), result[0], 1e-9);
    }
}

