package com.neuralnetwork.builder;

import com.neuralnetwork.activation.ActivationFunction;
import com.neuralnetwork.core.NeuralNetwork;
import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.factory.DefaultNeuralComponentFactory;
import com.neuralnetwork.factory.NeuralComponentFactory;
import com.neuralnetwork.layers.Layer;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.UUID;
import java.util.function.DoubleSupplier;

/**
 * Constructeur fluide (Pattern Builder) facilitant la création et le câblage
 * complet d'un {@link NeuralNetwork}.
 * <p>
 * Exemple d'utilisation pour un réseau 3-5-2 :
 * <pre>{@code
 * NeuralNetwork network = new NeuralNetworkBuilder()
 *     .addInputLayer(3)
 *     .addHiddenLayer(5, new ReLUActivation())
 *     .addOutputLayer(2, new IdentityActivation())
 *     .build();
 * }</pre>
 * </p>
 */
public class NeuralNetworkBuilder {

    private final NeuralComponentFactory factory;
    private final List<Layer> layers = new ArrayList<>();
    private String networkId = UUID.randomUUID().toString();
    private int hiddenLayerCounter = 0;
    private boolean hasInputLayer = false;
    private boolean hasOutputLayer = false;
    private DoubleSupplier weightSupplier;

    public NeuralNetworkBuilder() {
        this(new DefaultNeuralComponentFactory());
    }

    public NeuralNetworkBuilder(NeuralComponentFactory factory) {
        this.factory = Objects.requireNonNull(factory, "La fabrique de composants ne peut pas être null.");
        if (factory instanceof DefaultNeuralComponentFactory defaultFactory) {
            this.weightSupplier = defaultFactory::nextInitialWeight;
        } else {
            this.weightSupplier = () -> 0.5;
        }
    }

    /**
     * Définit un identifiant personnalisé pour le réseau à construire.
     */
    public NeuralNetworkBuilder withId(String networkId) {
        if (networkId == null || networkId.isBlank()) {
            throw new InvalidArchitectureException("L'identifiant du réseau ne peut pas être vide.");
        }
        this.networkId = networkId;
        return this;
    }

    /**
     * Définit un fournisseur personnalisé de poids initiaux (chaque poids doit être dans [0, 1]).
     */
    public NeuralNetworkBuilder withWeightSupplier(DoubleSupplier weightSupplier) {
        this.weightSupplier = Objects.requireNonNull(
                weightSupplier, "Le fournisseur de poids ne peut pas être null.");
        return this;
    }

    /**
     * Ajoute la couche d'entrée du réseau.
     *
     * @param size nombre de neurones d'entrée
     * @return ce builder
     */
    public NeuralNetworkBuilder addInputLayer(int size) {
        if (hasInputLayer) {
            throw new InvalidArchitectureException("Une InputLayer a déjà été ajoutée au builder.");
        }
        layers.add(factory.createInputLayer(size));
        hasInputLayer = true;
        return this;
    }

    /**
     * Ajoute une couche cachée au réseau.
     *
     * @param size       nombre de neurones cachés
     * @param activation fonction d'activation des neurones de cette couche
     * @return ce builder
     */
    public NeuralNetworkBuilder addHiddenLayer(int size, ActivationFunction activation) {
        if (!hasInputLayer) {
            throw new InvalidArchitectureException("L'InputLayer doit être ajoutée avant toute HiddenLayer.");
        }
        if (hasOutputLayer) {
            throw new InvalidArchitectureException("Impossible d'ajouter une HiddenLayer après l'OutputLayer.");
        }
        hiddenLayerCounter++;
        layers.add(factory.createHiddenLayer("hidden-" + hiddenLayerCounter, size, activation));
        return this;
    }

    /**
     * Ajoute la couche de sortie du réseau.
     *
     * @param size       nombre de neurones de sortie
     * @param activation fonction d'activation de sortie
     * @return ce builder
     */
    public NeuralNetworkBuilder addOutputLayer(int size, ActivationFunction activation) {
        if (!hasInputLayer) {
            throw new InvalidArchitectureException("L'InputLayer doit être ajoutée avant l'OutputLayer.");
        }
        if (hasOutputLayer) {
            throw new InvalidArchitectureException("Une OutputLayer a déjà été ajoutée au builder.");
        }
        layers.add(factory.createOutputLayer("output", size, activation));
        hasOutputLayer = true;
        return this;
    }

    /**
     * Construit, valide et connecte intégralement le {@link NeuralNetwork}.
     *
     * @return le réseau de neurones prêt à être configuré ou entraîné
     */
    public NeuralNetwork build() {
        if (!hasInputLayer || !hasOutputLayer) {
            throw new InvalidArchitectureException(
                    "Un réseau doit posséder au moins une InputLayer et une OutputLayer.");
        }
        NeuralNetwork network = new NeuralNetwork(networkId);
        for (Layer layer : layers) {
            network.addLayer(layer);
        }
        network.connectLayers(weightSupplier);
        return network;
    }
}

