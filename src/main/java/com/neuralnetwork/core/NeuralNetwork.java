package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.Layer;
import com.neuralnetwork.layers.OutputLayer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.UUID;
import java.util.function.DoubleSupplier;

/**
 * Représente un réseau de neurones artificiels multicouches.
 * <p>
 * Le réseau est composé d'une {@link InputLayer}, d'une ou plusieurs {@link HiddenLayer}
 * (ou aucune dans un perceptron simple), et d'une {@link OutputLayer}.
 * </p>
 */
public class NeuralNetwork {

    private final String id;
    private final List<Layer> layers = new ArrayList<>();
    private boolean connected = false;

    public NeuralNetwork() {
        this(UUID.randomUUID().toString());
    }

    public NeuralNetwork(String id) {
        if (id == null || id.isBlank()) {
            throw new InvalidArchitectureException("L'identifiant du réseau ne peut pas être vide.");
        }
        this.id = id;
    }

    /**
     * Ajoute une couche au réseau en vérifiant strictement l'ordre des couches :
     * InputLayer -> (HiddenLayer)* -> OutputLayer.
     *
     * @param layer couche à ajouter
     */
    public void addLayer(Layer layer) {
        Objects.requireNonNull(layer, "La couche à ajouter ne peut pas être null.");
        if (layer.getSize() == 0) {
            throw new InvalidArchitectureException("La couche '" + layer.getId() + "' doit contenir au moins un neurone.");
        }

        if (layers.isEmpty()) {
            if (!(layer instanceof InputLayer)) {
                throw new InvalidArchitectureException("La première couche du réseau doit être une InputLayer.");
            }
        } else {
            Layer lastLayer = layers.get(layers.size() - 1);
            if (lastLayer instanceof OutputLayer) {
                throw new InvalidArchitectureException("Aucune couche ne peut être ajoutée après la OutputLayer.");
            }
            if (layer instanceof InputLayer) {
                throw new InvalidArchitectureException("Le réseau ne peut contenir qu'une seule InputLayer en première position.");
            }
            if (!(layer instanceof HiddenLayer) && !(layer instanceof OutputLayer)) {
                throw new InvalidArchitectureException("Type de couche non supporté : " + layer.getClass().getSimpleName());
            }
        }

        layers.add(layer);
        connected = false;
    }

    /**
     * Établit les connexions complètes entre toutes les paires de couches consécutives
     * avec un poids initial par défaut de 0.5.
     */
    public void connectLayers() {
        connectLayers(() -> 0.5);
    }

    /**
     * Établit les connexions complètes entre toutes les paires de couches consécutives
     * en utilisant le fournisseur de poids fourni (poids initiaux dans [0, 1]).
     *
     * @param weightSupplier fournisseur de poids initiaux
     */
    public void connectLayers(DoubleSupplier weightSupplier) {
        Objects.requireNonNull(weightSupplier, "Le fournisseur de poids ne peut pas être null.");
        validateStructure();
        if (connected) {
            throw new InvalidArchitectureException("Les couches du réseau sont déjà connectées.");
        }

        for (int i = 0; i < layers.size() - 1; i++) {
            layers.get(i).connectTo(layers.get(i + 1), weightSupplier);
        }
        connected = true;
    }

    /**
     * Effectue une propagation avant (forward pass) à travers toutes les couches du réseau.
     *
     * @param input vecteur d'entrée
     * @return vecteur de sortie produit par la couche de sortie
     */
    public double[] propagateForward(double[] input) {
        validateStructure();
        if (!connected) {
            throw new InvalidArchitectureException("Les couches doivent être connectées avant la propagation.");
        }
        double[] currentSignal = input;
        for (Layer layer : layers) {
            currentSignal = layer.forward(currentSignal);
        }
        return currentSignal;
    }

    /**
     * Vérifie que le réseau possède une structure valide (au moins une InputLayer et une OutputLayer).
     */
    public void validateStructure() {
        if (layers.size() < 2) {
            throw new InvalidArchitectureException("Le réseau doit contenir au moins une InputLayer et une OutputLayer.");
        }
        if (!(layers.get(0) instanceof InputLayer)) {
            throw new InvalidArchitectureException("La première couche doit être une InputLayer.");
        }
        if (!(layers.get(layers.size() - 1) instanceof OutputLayer)) {
            throw new InvalidArchitectureException("La dernière couche doit être une OutputLayer.");
        }
    }

    public String getId() {
        return id;
    }

    public List<Layer> getLayers() {
        return Collections.unmodifiableList(layers);
    }

    public boolean isConnected() {
        return connected;
    }

    public int getTotalNeurons() {
        return layers.stream().mapToInt(Layer::getSize).sum();
    }

    public int getTotalConnections() {
        return layers.stream()
                .flatMap(layer -> layer.getNeurons().stream())
                .mapToInt(neuron -> neuron.getOutgoingConnections().size())
                .sum();
    }
}

