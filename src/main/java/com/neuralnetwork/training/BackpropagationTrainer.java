package com.neuralnetwork.training;

import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.Layer;
import com.neuralnetwork.layers.OutputLayer;
import com.neuralnetwork.layers.decorators.LayerDecorator;

import java.util.List;
import java.util.Objects;

/**
 * Implémentation de l'algorithme de rétropropagation du gradient (Backpropagation)
 * et de descente de gradient stochastique (SGD) par échantillon.
 * <p>
 * Limites documentées :
 * <ul>
 *     <li>Utilise une descente de gradient stochastique à pas fixe sans momentum ni Adam.</li>
 *     <li>Les couches décorées par normalisation appliquent la rétropropagation sur les neurones sous-jacents
 *     sans dériver le graphe de normalisation par lot.</li>
 * </ul>
 * </p>
 */
public class BackpropagationTrainer implements Trainer {

    private final LossFunction lossFunction;

    public BackpropagationTrainer() {
        this(new MeanSquaredErrorLoss());
    }

    public BackpropagationTrainer(LossFunction lossFunction) {
        this.lossFunction = Objects.requireNonNull(lossFunction, "La fonction de perte ne peut pas être null.");
    }

    @Override
    public double train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double learningRate) {
        List<Layer> layers = network.getLayers();
        Layer lastBase = LayerDecorator.unwrap(layers.get(layers.size() - 1));
        boolean isSoftmaxOutput = (lastBase instanceof OutputLayer out)
                && out.getVectorActivation() != null
                && out.getVectorActivation().isVectorFunction();

        LossFunction effectiveLoss = isSoftmaxOutput ? new CrossEntropyLoss() : lossFunction;
        double averageLoss = 0.0;

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double totalLoss = 0.0;
            for (int sample = 0; sample < inputs.length; sample++) {
                double[] predicted = network.propagateForward(inputs[sample]);
                double[] target = targets[sample];
                totalLoss += effectiveLoss.computeLoss(predicted, target);

                computeOutputDeltas(layers.get(layers.size() - 1), predicted, target, effectiveLoss, isSoftmaxOutput);
                computeHiddenDeltas(layers);
                updateWeightsAndBiases(layers, learningRate);
            }
            averageLoss = totalLoss / inputs.length;
            network.updateTrainingMetrics(epoch, averageLoss);
        }
        return averageLoss;
    }

    private void computeOutputDeltas(Layer outputLayer, double[] predicted, double[] target,
                                     LossFunction effectiveLoss, boolean isSoftmaxOutput) {
        double[] lossGrad = effectiveLoss.computeOutputGradient(predicted, target);
        List<Neuron> outputNeurons = outputLayer.getNeurons();
        for (int j = 0; j < outputNeurons.size(); j++) {
            Neuron neuron = outputNeurons.get(j);
            double delta = isSoftmaxOutput
                    ? lossGrad[j]
                    : lossGrad[j] * neuron.getActivationFunction().derivative(neuron.getWeightedSum());
            neuron.setDelta(delta);
        }
    }

    private void computeHiddenDeltas(List<Layer> layers) {
        for (int l = layers.size() - 2; l >= 1; l--) {
            List<Neuron> hiddenNeurons = layers.get(l).getNeurons();
            for (Neuron neuron : hiddenNeurons) {
                double downstreamError = 0.0;
                for (Connection conn : neuron.getOutgoingConnections()) {
                    downstreamError += conn.getWeight() * conn.getTarget().getDelta();
                }
                double delta = downstreamError * neuron.getActivationFunction().derivative(neuron.getWeightedSum());
                neuron.setDelta(delta);
            }
        }
    }

    private void updateWeightsAndBiases(List<Layer> layers, double learningRate) {
        for (int l = 1; l < layers.size(); l++) {
            for (Neuron neuron : layers.get(l).getNeurons()) {
                double delta = neuron.getDelta();
                for (Connection conn : neuron.getIncomingConnections()) {
                    double updatedWeight = conn.getWeight() - learningRate * delta * conn.getSource().getOutput();
                    conn.setWeight(updatedWeight);
                }
                neuron.setBias(neuron.getBias() - learningRate * delta);
            }
        }
    }
}

