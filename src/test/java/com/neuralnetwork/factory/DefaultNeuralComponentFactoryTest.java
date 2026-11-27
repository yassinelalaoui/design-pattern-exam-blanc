package com.neuralnetwork.factory;

import com.neuralnetwork.activation.ReLUActivation;
import com.neuralnetwork.activation.SigmoidActivation;
import com.neuralnetwork.activation.SoftmaxActivation;
import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.OutputLayer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DefaultNeuralComponentFactoryTest {

    @Test
    void shouldCreateLayersWithRequestedSizes() {
        DefaultNeuralComponentFactory factory = new DefaultNeuralComponentFactory(42L, 0.0);

        InputLayer input = factory.createInputLayer(3);
        HiddenLayer hidden = factory.createHiddenLayer("h1", 5, new ReLUActivation());
        OutputLayer output = factory.createOutputLayer("out", 2, new SigmoidActivation());

        assertEquals(3, input.getSize());
        assertEquals(5, hidden.getSize());
        assertEquals(2, output.getSize());
    }

    @Test
    void shouldConfigureVectorActivationForSoftmaxOutputLayer() {
        DefaultNeuralComponentFactory factory = new DefaultNeuralComponentFactory();
        OutputLayer output = factory.createOutputLayer("out", 3, new SoftmaxActivation());

        assertNotNull(output.getVectorActivation());
        assertTrue(output.getVectorActivation().isVectorFunction());
    }

    @Test
    void shouldRejectInvalidSizesOrVectorActivationOnHiddenLayer() {
        DefaultNeuralComponentFactory factory = new DefaultNeuralComponentFactory();

        assertThrows(InvalidArchitectureException.class, () -> factory.createInputLayer(0));
        assertThrows(InvalidArchitectureException.class, () -> factory.createHiddenLayer("h", -1, new ReLUActivation()));
        assertThrows(InvalidArchitectureException.class, () -> factory.createHiddenLayer("h", 3, new SoftmaxActivation()));
    }
}

