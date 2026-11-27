package com.neuralnetwork;

import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.activation.ReLUActivation;
import com.neuralnetwork.activation.SigmoidActivation;
import com.neuralnetwork.activation.adapter.LegacyActivationAdapter;
import com.neuralnetwork.activation.adapter.LegacyScaledSigmoid;
import com.neuralnetwork.builder.NeuralNetworkBuilder;
import com.neuralnetwork.config.NeuralNetworkConfig;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.factory.DefaultNeuralComponentFactory;
import com.neuralnetwork.observer.DashboardObserver;
import com.neuralnetwork.security.Role;
import com.neuralnetwork.security.SecurityContext;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;

import java.util.Arrays;

/**
 * Démonstration exécutable complète du framework de réseau de neurones :
 * <ul>
 *     <li>Construction du réseau de référence 3-5-2 (25 connexions).</li>
 *     <li>Apprentissage du problème XOR par rétropropagation du gradient.</li>
 *     <li>Utilisation de l'adaptateur {@link LegacyActivationAdapter}.</li>
 *     <li>Suivi par {@link DashboardObserver} et sécurisation/journalisation via Spring AOP.</li>
 * </ul>
 */
public class NeuralNetworkDemoApplication {

    public static void main(String[] args) {
        try (AnnotationConfigApplicationContext context =
                     new AnnotationConfigApplicationContext(NeuralNetworkConfig.class)) {

            SecurityContext.setCurrentRole(Role.ADMIN);

            System.out.println("=== 1. Démonstration du réseau de référence 3-5-2 ===");
            NeuralNetwork ref352 = new NeuralNetworkBuilder(new DefaultNeuralComponentFactory(42L, 0.0))
                    .withId("reference-3-5-2")
                    .addInputLayer(3)
                    .addHiddenLayer(5, new ReLUActivation())
                    .addOutputLayer(2, new IdentityActivation())
                    .build();

            DashboardObserver dashboard = new DashboardObserver();
            ref352.attach(dashboard);
            System.out.printf("Couches=%d | Neurones=%d | Connexions=%d%n",
                    ref352.getLayers().size(), ref352.getTotalNeurons(), ref352.getTotalConnections());

            System.out.println("\n=== 2. Apprentissage XOR (2-4-1 Sigmoid) ===");
            DefaultNeuralComponentFactory xorFactory = new DefaultNeuralComponentFactory(123L, 0.0);
            NeuralNetwork xorNet = context.getBean(NeuralNetwork.class);
            xorNet.attach(dashboard);

            xorNet.addLayer(xorFactory.createInputLayer(2));
            xorNet.addLayer(xorFactory.createHiddenLayer("hidden-1", 4, new SigmoidActivation()));
            xorNet.addLayer(xorFactory.createOutputLayer("output", 1, new SigmoidActivation()));
            xorNet.connectLayers(xorFactory::nextInitialWeight);

            double[][] xorInputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
            double[][] xorTargets = {{0}, {1}, {1}, {0}};

            xorNet.fit(xorInputs, xorTargets, 8000, 0.5);
            dashboard.displayDashboard();

            SecurityContext.setCurrentRole(Role.USER);
            for (int i = 0; i < xorInputs.length; i++) {
                double[] pred = xorNet.predict(xorInputs[i]);
                System.out.printf("XOR%s -> prédit=%.4f (attendu=%.0f)%n",
                        Arrays.toString(xorInputs[i]), pred[0], xorTargets[i][0]);
            }

            System.out.println("\n=== 3. Démonstration LegacyActivationAdapter ===");
            LegacyActivationAdapter adapted = new LegacyActivationAdapter(new LegacyScaledSigmoid(), 2.0);
            System.out.printf("LegacyScaledSigmoid(x=1.0, gain=2.0) = %.6f%n", adapted.activate(1.0));
        } finally {
            SecurityContext.clear();
        }
    }
}

