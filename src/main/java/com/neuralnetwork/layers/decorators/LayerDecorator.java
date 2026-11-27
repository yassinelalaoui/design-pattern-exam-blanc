package com.neuralnetwork.layers.decorators;

import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.Layer;

import java.util.List;
import java.util.Objects;
import java.util.function.DoubleSupplier;

/**
 * Classe abstraite de base pour le pattern Decorator appliqué aux couches ({@link Layer}).
 * <p>
 * Permet d'enrichir dynamiquement le comportement d'une couche (normalisation, dropout, etc.)
 * tout en préservant son contrat et sans modifier les classes de couches concrètes.
 * </p>
 */
public abstract class LayerDecorator extends Layer {

    protected final Layer wrappedLayer;

    protected LayerDecorator(Layer wrappedLayer) {
        super(Objects.requireNonNull(wrappedLayer, "La couche décorée ne peut pas être null.").getId());
        this.wrappedLayer = wrappedLayer;
    }

    public Layer getWrappedLayer() {
        return wrappedLayer;
    }

    /**
     * Retourne la couche métier sous-jacente en dépilant tous les décorateurs.
     */
    public static Layer unwrap(Layer layer) {
        Layer current = layer;
        while (current instanceof LayerDecorator decorator) {
            current = decorator.getWrappedLayer();
        }
        return current;
    }

    @Override
    public void addNeuron(Neuron neuron) {
        wrappedLayer.addNeuron(neuron);
    }

    @Override
    public List<Connection> connectTo(Layer nextLayer, DoubleSupplier weightSupplier) {
        return wrappedLayer.connectTo(unwrap(nextLayer), weightSupplier);
    }

    @Override
    public List<Neuron> getNeurons() {
        return wrappedLayer.getNeurons();
    }

    @Override
    public int getSize() {
        return wrappedLayer.getSize();
    }

    @Override
    public void setTrainingMode(boolean trainingMode) {
        wrappedLayer.setTrainingMode(trainingMode);
    }
}

