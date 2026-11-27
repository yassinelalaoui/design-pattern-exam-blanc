package com.neuralnetwork.state;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.activation.SigmoidActivation;
import com.neuralnetwork.builder.NeuralNetworkBuilder;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidNetworkStateException;
import com.neuralnetwork.layers.HiddenLayer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NetworkStateTest {

    private NeuralNetwork createSampleNetwork() {
        return new NeuralNetworkBuilder()
                .withWeightSupplier(() -> 0.5)
                .addInputLayer(2)
                .addHiddenLayer(2, new SigmoidActivation())
                .addOutputLayer(1, new IdentityActivation())
                .build();
    }

    @Test
    void shouldStartInConstructionStateAndRejectPredict() {
        NeuralNetwork network = createSampleNetwork();
        assertEquals("Construction", network.getStateName());
        assertInstanceOf(ConstructionState.class, network.getState());

        assertThrows(InvalidNetworkStateException.class,
                () -> network.predict(new double[]{1.0, 0.0}));
    }

    @Test
    void shouldTransitionFromConstructionToTrainedAndAllowPredict() {
        NeuralNetwork network = createSampleNetwork();
        double[][] inputs = {{0.0, 0.0}, {1.0, 1.0}};
        double[][] targets = {{0.0}, {1.0}};

        network.fit(inputs, targets, 5, 0.1);

        assertEquals("Trained", network.getStateName());
        assertInstanceOf(TrainedState.class, network.getState());

        double[] prediction = network.predict(new double[]{1.0, 1.0});
        assertEquals(1, prediction.length);
    }

    @Test
    void shouldRejectPredictionAndStructuralChangesDuringTrainingState() {
        NeuralNetwork network = createSampleNetwork();
        TrainingState trainingState = new TrainingState();

        assertThrows(InvalidNetworkStateException.class,
                () -> trainingState.predict(network, new double[]{1.0, 0.0}));
        assertThrows(InvalidNetworkStateException.class,
                () -> trainingState.addLayer(network, new HiddenLayer("extra")));
        assertThrows(InvalidNetworkStateException.class,
                () -> trainingState.train(network, new double[][]{{0, 0}}, new double[][]{{0}}, 1, 0.1));
    }

    @Test
    void shouldRejectStructuralChangesOnceTrained() {
        NeuralNetwork network = createSampleNetwork();
        network.train(new double[][]{{0.0, 1.0}}, new double[][]{{1.0}}, 2, 0.1);

        assertThrows(InvalidNetworkStateException.class,
                () -> network.addLayer(new HiddenLayer("late")));
    }
}

