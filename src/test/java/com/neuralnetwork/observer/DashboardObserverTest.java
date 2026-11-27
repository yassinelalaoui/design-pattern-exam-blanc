package com.neuralnetwork.observer;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.activation.ReLUActivation;
import com.neuralnetwork.builder.NeuralNetworkBuilder;
import com.neuralnetwork.core.NeuralNetwork;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class DashboardObserverTest {

    @Test
    void shouldNotifyDashboardOnStateTransitionsAndTraining() {
        NeuralNetwork network = new NeuralNetworkBuilder()
                .withWeightSupplier(() -> 0.5)
                .addInputLayer(3)
                .addHiddenLayer(5, new ReLUActivation())
                .addOutputLayer(2, new IdentityActivation())
                .build();

        DashboardObserver dashboard = new DashboardObserver();
        List<String> recordedStates = new ArrayList<>();
        NetworkObserver stateTracker = (net, event) -> {
            if (event.startsWith("STATE_CHANGED:")) {
                recordedStates.add(net.getStateName());
            }
        };

        network.attach(dashboard);
        network.attach(stateTracker);

        network.train(new double[][]{{1.0, 2.0, 3.0}}, new double[][]{{1.0, 1.0}}, 3, 0.05);

        assertEquals(List.of("Training", "Trained"), recordedStates);
        assertEquals("Trained", dashboard.getCurrentState());
        assertEquals(3, dashboard.getLayerCount());
        assertEquals(10, dashboard.getNeuronCount());
        assertEquals(25, dashboard.getConnectionCount());
        assertEquals(3, dashboard.getEpochsCompleted());
        assertTrue(dashboard.formatDashboard().contains("Trained"));
        assertTrue(dashboard.getNotificationCount() >= 3);
    }

    @Test
    void shouldAllowDetachingObserver() {
        NeuralNetwork network = new NeuralNetworkBuilder()
                .addInputLayer(2)
                .addOutputLayer(1, new IdentityActivation())
                .build();

        DashboardObserver dashboard = new DashboardObserver();
        network.attach(dashboard);
        network.detach(dashboard);

        network.train(new double[][]{{1.0, 1.0}}, new double[][]{{1.0}}, 1, 0.1);
        assertEquals(0, dashboard.getNotificationCount());
    }
}

