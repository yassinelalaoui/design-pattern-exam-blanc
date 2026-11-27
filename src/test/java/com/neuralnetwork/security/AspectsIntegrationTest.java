package com.neuralnetwork.security;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.activation.ReLUActivation;
import com.neuralnetwork.aspects.LoggingAspect;
import com.neuralnetwork.config.NeuralNetworkConfig;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.UnauthorizedAccessException;
import com.neuralnetwork.factory.NeuralComponentFactory;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.context.ApplicationContext;
import org.springframework.test.context.junit.jupiter.SpringJUnitConfig;

import static org.junit.jupiter.api.Assertions.*;

@SpringJUnitConfig(NeuralNetworkConfig.class)
class AspectsIntegrationTest {

    @Autowired
    private ApplicationContext context;

    @Autowired
    private NeuralComponentFactory factory;

    @Autowired
    private LoggingAspect loggingAspect;

    private NeuralNetwork network;

    @BeforeEach
    void setUp() {
        loggingAspect.clearLogs();
        SecurityContext.clear();
        network = context.getBean(NeuralNetwork.class);
    }

    @AfterEach
    void tearDown() {
        SecurityContext.clear();
    }

    @Test
    void shouldRejectAllProtectedOperationsWhenNoRoleIsAuthenticated() {
        assertThrows(UnauthorizedAccessException.class,
                () -> network.addLayer(factory.createInputLayer(2)));
        assertTrue(loggingAspect.getRecordedLogs().stream()
                .anyMatch(log -> log.contains("EXCEPTION UnauthorizedAccessException")));
    }

    @Test
    void shouldEnforceRoleBasedAccessControlAndLogAllOperations() {
        // ADMIN peut construire la structure
        SecurityContext.setCurrentRole(Role.ADMIN);
        network.addLayer(factory.createInputLayer(2));
        network.addLayer(factory.createHiddenLayer("h1", 3, new ReLUActivation()));
        network.addLayer(factory.createOutputLayer("out", 1, new IdentityActivation()));
        network.connectLayers(() -> 0.5);

        // USER ne peut pas entraîner le réseau
        SecurityContext.setCurrentRole(Role.USER);
        assertThrows(UnauthorizedAccessException.class,
                () -> network.train(new double[][]{{1.0, 1.0}}, new double[][]{{1.0}}, 2, 0.1));

        // TRAINER ne peut pas modifier la structure, mais peut entraîner
        SecurityContext.setCurrentRole(Role.TRAINER);
        assertThrows(UnauthorizedAccessException.class,
                () -> network.addLayer(factory.createHiddenLayer("h2", 2, new ReLUActivation())));
        network.fit(new double[][]{{1.0, 1.0}}, new double[][]{{1.0}}, 2, 0.1);
        assertEquals("Trained", network.getStateName());

        // USER peut effectuer une prédiction sur le réseau entraîné
        SecurityContext.setCurrentRole(Role.USER);
        double[] prediction = network.predict(new double[]{1.0, 1.0});
        assertEquals(1, prediction.length);

        // Vérification des journaux AOP
        assertTrue(loggingAspect.getRecordedLogs().stream().anyMatch(l -> l.contains("[AJOUT_COUCHE]")));
        assertTrue(loggingAspect.getRecordedLogs().stream().anyMatch(l -> l.contains("[AJOUT_CONNEXION]")));
        assertTrue(loggingAspect.getRecordedLogs().stream().anyMatch(l -> l.contains("[ENTRAINEMENT]")));
        assertTrue(loggingAspect.getRecordedLogs().stream().anyMatch(l -> l.contains("[PREDICTION]") && l.contains("SUCCÈS")));
        assertTrue(loggingAspect.getRecordedLogs().stream().anyMatch(l -> l.contains("EXCEPTION UnauthorizedAccessException")));
    }
}

