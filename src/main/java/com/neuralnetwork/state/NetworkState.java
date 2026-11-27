package com.neuralnetwork.state;

import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.layers.Layer;

import java.util.function.DoubleSupplier;

/**
 * Interface State (Pattern State) définissant les opérations du cycle de vie
 * d'un {@link NeuralNetwork} et leur autorisation selon l'état courant.
 */
public interface NetworkState {

    String getStateName();

    void addLayer(NeuralNetwork network, Layer layer);

    void connectLayers(NeuralNetwork network, DoubleSupplier weightSupplier);

    void fit(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate);

    void train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate);

    double[] predict(NeuralNetwork network, double[] input);
}

