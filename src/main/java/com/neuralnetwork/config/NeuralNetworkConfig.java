package com.neuralnetwork.config;

import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.factory.DefaultNeuralComponentFactory;
import com.neuralnetwork.factory.NeuralComponentFactory;
import org.springframework.beans.factory.config.ConfigurableBeanFactory;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.ComponentScan;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.EnableAspectJAutoProxy;
import org.springframework.context.annotation.Scope;

/**
 * Configuration Spring activant AspectJ Auto-Proxy pour les aspects de journalisation et de sécurité.
 */
@Configuration
@EnableAspectJAutoProxy(proxyTargetClass = true)
@ComponentScan(basePackages = "com.neuralnetwork")
public class NeuralNetworkConfig {

    @Bean
    public NeuralComponentFactory neuralComponentFactory() {
        return new DefaultNeuralComponentFactory();
    }

    @Bean
    @Scope(ConfigurableBeanFactory.SCOPE_PROTOTYPE)
    public NeuralNetwork neuralNetwork() {
        return new NeuralNetwork();
    }
}

