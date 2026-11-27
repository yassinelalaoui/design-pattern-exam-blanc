package com.neuralnetwork.factory;

import com.neuralnetwork.activation.ActivationFunction;
import com.neuralnetwork.activation.IdentityActivation;
import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.OutputLayer;

import java.util.Objects;
import java.util.Random;

/**
 * Implémentation par défaut de {@link NeuralComponentFactory}.
 * <p>
 * Centralise l'instanciation des couches, neurones et connexions avec des poids
 * initiaux dans [0, 1] et une gestion cohérente des activations scalaires et vectorielles.
 * </p>
 */
public class DefaultNeuralComponentFactory implements NeuralComponentFactory {

    private final Random random;
    private final double defaultBias;

    public DefaultNeuralComponentFactory() {
        this(new Random(), 0.0);
    }

    public DefaultNeuralComponentFactory(long seed, double defaultBias) {
        this(new Random(seed), defaultBias);
    }

    public DefaultNeuralComponentFactory(Random random, double defaultBias) {
        this.random = Objects.requireNonNull(random, "Le générateur aléatoire ne peut pas être null.");
        this.defaultBias = defaultBias;
    }

    @Override
    public InputLayer createInputLayer(int size) {
        validateSize(size, "InputLayer");
        InputLayer layer = new InputLayer("input");
        ActivationFunction identity = new IdentityActivation();
        for (int i = 0; i < size; i++) {
            layer.addNeuron(createNeuron("input-n" + (i + 1), 0.0, identity));
        }
        return layer;
    }

    @Override
    public HiddenLayer createHiddenLayer(String id, int size, ActivationFunction activation) {
        validateSize(size, "HiddenLayer");
        Objects.requireNonNull(activation, "La fonction d'activation de la couche cachée ne peut pas être null.");
        if (activation.isVectorFunction()) {
            throw new InvalidArchitectureException(
                    "Une fonction vectorielle (ex. Softmax) n'est pas supportée sur une HiddenLayer.");
        }
        HiddenLayer layer = new HiddenLayer(id);
        for (int i = 0; i < size; i++) {
            layer.addNeuron(createNeuron(id + "-n" + (i + 1), defaultBias, activation));
        }
        return layer;
    }

    @Override
    public OutputLayer createOutputLayer(String id, int size, ActivationFunction activation) {
        validateSize(size, "OutputLayer");
        Objects.requireNonNull(activation, "La fonction d'activation de la couche de sortie ne peut pas être null.");

        if (activation.isVectorFunction()) {
            OutputLayer layer = new OutputLayer(id, activation);
            ActivationFunction identity = new IdentityActivation();
            for (int i = 0; i < size; i++) {
                layer.addNeuron(createNeuron(id + "-n" + (i + 1), defaultBias, identity));
            }
            return layer;
        }

        OutputLayer layer = new OutputLayer(id);
        for (int i = 0; i < size; i++) {
            layer.addNeuron(createNeuron(id + "-n" + (i + 1), defaultBias, activation));
        }
        return layer;
    }

    @Override
    public Neuron createNeuron(String id, double bias, ActivationFunction activation) {
        return new Neuron(id, bias, activation);
    }

    @Override
    public Connection createConnection(Neuron source, Neuron target, double weight) {
        return new Connection(source, target, weight);
    }

    /**
     * Génère un poids initial aléatoire compris dans l'intervalle [0, 1].
     *
     * @return poids initial dans [0, 1]
     */
    public double nextInitialWeight() {
        return random.nextDouble();
    }

    private void validateSize(int size, String layerType) {
        if (size <= 0) {
            throw new InvalidArchitectureException(
                    "La taille de " + layerType + " doit être strictement positive, reçu : " + size);
        }
    }
}

