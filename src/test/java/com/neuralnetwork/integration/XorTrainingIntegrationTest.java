package com.neuralnetwork.integration;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.activation.ReLUActivation;
import com.neuralnetwork.activation.SigmoidActivation;
import com.neuralnetwork.activation.SoftmaxActivation;
import com.neuralnetwork.builder.NeuralNetworkBuilder;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidNetworkStateException;
import com.neuralnetwork.factory.DefaultNeuralComponentFactory;
import com.neuralnetwork.observer.DashboardObserver;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class XorTrainingIntegrationTest {

    @Test
    void shouldLearnXorFunctionThroughBackpropagation() {
        DefaultNeuralComponentFactory factory = new DefaultNeuralComponentFactory(42L, 0.0);
        NeuralNetwork network = new NeuralNetworkBuilder(factory)
                .withId("xor-net")
                .addInputLayer(2)
                .addHiddenLayer(4, new SigmoidActivation())
                .addOutputLayer(1, new SigmoidActivation())
                .build();

        DashboardObserver dashboard = new DashboardObserver();
        List<String> states = new ArrayList<>();
        network.attach(dashboard);
        network.attach((net, event) -> {
            if (event.startsWith("STATE_CHANGED:")) {
                states.add(net.getStateName());
            }
        });

        double[][] inputs = {
                {0.0, 0.0},
                {0.0, 1.0},
                {1.0, 0.0},
                {1.0, 1.0}
        };
        double[][] targets = {
                {0.0},
                {1.0},
                {1.0},
                {0.0}
        };

        // Prédiction interdite avant entraînement
        assertThrows(InvalidNetworkStateException.class, () -> network.predict(new double[]{0.0, 1.0}));

        // Entraînement via fit() -> délègue à train()
        network.fit(inputs, targets, 10000, 0.5);

        assertEquals(List.of("Training", "Trained"), states);
        assertEquals("Trained", network.getStateName());
        assertTrue(network.getLastLoss() < 0.02, "La perte finale devrait être < 0.02, obtenue : " + network.getLastLoss());

        // Vérification mathématique des 4 cas XOR
        assertTrue(network.predict(new double[]{0.0, 0.0})[0] < 0.15);
        assertTrue(network.predict(new double[]{0.0, 1.0})[0] > 0.85);
        assertTrue(network.predict(new double[]{1.0, 0.0})[0] > 0.85);
        assertTrue(network.predict(new double[]{1.0, 1.0})[0] < 0.15);
    }

    @Test
    void shouldTrain352NetworkWithSoftmaxAndCrossEntropy() {
        DefaultNeuralComponentFactory factory = new DefaultNeuralComponentFactory(7L, 0.0);
        NeuralNetwork network = new NeuralNetworkBuilder(factory)
                .withId("ref-3-5-2-softmax")
                .addInputLayer(3)
                .addHiddenLayer(5, new ReLUActivation())
                .addOutputLayer(2, new SoftmaxActivation())
                .build();

        assertEquals(25, network.getTotalConnections());

        double[][] inputs = {
                {1.0, 0.0, 0.0},
                {0.0, 0.0, 1.0}
        };
        double[][] targets = {
                {1.0, 0.0},
                {0.0, 1.0}
        };

        network.train(inputs, targets, 300, 0.1);
        assertEquals("Trained", network.getStateName());

        double[] pred0 = network.predict(new double[]{1.0, 0.0, 0.0});
        double[] pred1 = network.predict(new double[]{0.0, 0.0, 1.0});
        assertEquals(1.0, pred0[0] + pred0[1], 1e-9);
        assertTrue(pred0[0] > pred0[1]);
        assertTrue(pred1[1] > pred1[0]);
    }
}

