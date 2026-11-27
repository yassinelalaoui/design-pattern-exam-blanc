package com.neuralnetwork.layers;

import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.exceptions.InvalidArchitectureException;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.function.DoubleSupplier;

/**
 * Représente une couche abstraite d'un réseau de neurones.
 * <p>
 * Une couche regroupe un ensemble ordonné de neurones et assure la propagation avant
 * ainsi que la connexion complète vers la couche suivante.
 * </p>
 */
public abstract class Layer {

    private final String id;
    protected final List<Neuron> neurons = new ArrayList<>();

    protected Layer(String id) {
        if (id == null || id.isBlank()) {
            throw new InvalidArchitectureException("L'identifiant de la couche ne peut pas être vide.");
        }
        this.id = id;
    }

    /**
     * Propage les signaux à travers cette couche.
     *
     * @param inputs vecteur d'entrée de la couche
     * @return vecteur des sorties produites par la couche
     */
    public abstract double[] forward(double[] inputs);

    /**
     * Ajoute un neurone à cette couche après validation.
     *
     * @param neuron neurone à ajouter
     */
    public void addNeuron(Neuron neuron) {
        Objects.requireNonNull(neuron, "Le neurone ne peut pas être null.");
        boolean duplicateId = neurons.stream().anyMatch(n -> n.getId().equals(neuron.getId()));
        if (duplicateId) {
            throw new InvalidArchitectureException(
                    "Un neurone avec l'identifiant '" + neuron.getId() + "' existe déjà dans la couche '" + id + "'.");
        }
        neurons.add(neuron);
    }

    /**
     * Connecte chaque neurone de cette couche à chaque neurone de la couche suivante.
     *
     * @param nextLayer      couche cible suivante
     * @param weightSupplier fournisseur de poids initiaux (dans [0, 1])
     * @return la liste des connexions créées
     */
    public List<Connection> connectTo(Layer nextLayer, DoubleSupplier weightSupplier) {
        Objects.requireNonNull(nextLayer, "La couche suivante ne peut pas être null.");
        Objects.requireNonNull(weightSupplier, "Le fournisseur de poids ne peut pas être null.");
        if (this == nextLayer) {
            throw new InvalidArchitectureException("Une couche ne peut pas être connectée à elle-même.");
        }
        if (this.neurons.isEmpty() || nextLayer.getNeurons().isEmpty()) {
            throw new InvalidArchitectureException("Impossible de connecter des couches vides.");
        }

        List<Connection> created = new ArrayList<>();
        for (Neuron source : this.neurons) {
            for (Neuron target : nextLayer.getNeurons()) {
                boolean alreadyConnected = source.getOutgoingConnections().stream()
                        .anyMatch(c -> c.getTarget() == target);
                if (alreadyConnected) {
                    throw new InvalidArchitectureException(
                            "Connexion déjà existante entre " + source.getId() + " et " + target.getId());
                }
                Connection connection = new Connection(source, target, weightSupplier.getAsDouble());
                source.addOutgoingConnection(connection);
                target.addIncomingConnection(connection);
                created.add(connection);
            }
        }
        return created;
    }

    public String getId() {
        return id;
    }

    public List<Neuron> getNeurons() {
        return Collections.unmodifiableList(neurons);
    }

    public int getSize() {
        return neurons.size();
    }

    /**
     * Configure le mode entraînement/inférence de la couche (utilisé notamment par les décorateurs).
     *
     * @param trainingMode {@code true} pendant l'entraînement, {@code false} en prédiction
     */
    public void setTrainingMode(boolean trainingMode) {
        // Par défaut, aucun comportement spécifique hors décorateurs
    }
}

