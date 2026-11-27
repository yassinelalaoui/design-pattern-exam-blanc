package com.neuralnetwork.training;

import com.neuralnetwork.activation.SigmoidActivation;
import com.neuralnetwork.builder.NeuralNetworkBuilder;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.factory.DefaultNeuralComponentFactory;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests unitaires du BackpropagationTrainer.
 */
class BackpropagationTrainerTest {

    private NeuralNetwork buildSimpleNetwork(long seed) {
        DefaultNeuralComponentFactory factory = new DefaultNeuralComponentFactory(seed, 0.0);
        return new NeuralNetworkBuilder(factory)
                .addInputLayer(2)
                .addHiddenLayer(3, new SigmoidActivation())
                .addOutputLayer(1, new SigmoidActivation())
                .build();
    }

    @Test
    void shouldReturnDecreasingLossOverEpochs() {
        NeuralNetwork network = buildSimpleNetwork(123L);
        double[][] inputs = {{0.0, 1.0}, {1.0, 0.0}};
        double[][] targets = {{1.0}, {1.0}};

        BackpropagationTrainer trainer = new BackpropagationTrainer();
        double loss1 = trainer.train(network, inputs, targets, 1, 0.5);
        double loss2 = trainer.train(network, inputs, targets, 500, 0.5);

        assertTrue(loss2 < loss1,
                "Loss should decrease with more training: loss1=" + loss1 + ", loss2=" + loss2);
    }

    @Test
    void shouldUpdateNetworkMetricsAfterTraining() {
        NeuralNetwork network = buildSimpleNetwork(99L);
        double[][] inputs = {{1.0, 0.0}};
        double[][] targets = {{0.0}};

        network.train(inputs, targets, 10, 0.1);

        assertEquals(10, network.getEpochsCompleted());
        assertTrue(Double.isFinite(network.getLastLoss()));
    }

    @Test
    void shouldRejectZeroOrNegativeEpochs() {
        NeuralNetwork network = buildSimpleNetwork(1L);
        double[][] inputs = {{1.0, 0.0}};
        double[][] targets = {{1.0}};

        assertThrows(InvalidArchitectureException.class,
                () -> network.performTraining(inputs, targets, 0, 0.1));
        assertThrows(InvalidArchitectureException.class,
                () -> network.performTraining(inputs, targets, -1, 0.1));
    }

    @Test
    void shouldRejectZeroOrNegativeLearningRate() {
        NeuralNetwork network = buildSimpleNetwork(1L);
        double[][] inputs = {{1.0, 0.0}};
        double[][] targets = {{1.0}};

        assertThrows(InvalidArchitectureException.class,
                () -> network.performTraining(inputs, targets, 10, 0.0));
        assertThrows(InvalidArchitectureException.class,
                () -> network.performTraining(inputs, targets, 10, -0.01));
    }

    @Test
    void shouldAllowCustomLossFunction() {
        NeuralNetwork network = buildSimpleNetwork(77L);
        BackpropagationTrainer trainer = new BackpropagationTrainer(new MeanSquaredErrorLoss());
        network.setTrainer(trainer);

        double[][] inputs = {{0.0, 0.0}};
        double[][] targets = {{0.5}};
        network.train(inputs, targets, 50, 0.1);

        assertTrue(Double.isFinite(network.getLastLoss()));
    }
}

