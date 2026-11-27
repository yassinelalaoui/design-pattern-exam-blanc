package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;

import java.util.Objects;
import java.util.UUID;

/**
 * Représente une connexion synaptique dirigée et pondérée entre un neurone source
 * et un neurone destination.
 * <p>
 * Dans le modèle initial, le poids {@code weight} est compris dans l'intervalle [0, 1].
 * Lors de l'apprentissage, ce poids peut être ajusté librement par descente de gradient.
 * </p>
 */
public class Connection {

    private final String id;
    private final Neuron source;
    private final Neuron target;
    private double weight;

    /**
     * Crée une connexion entre deux neurones avec un poids initial compris dans [0, 1].
     *
     * @param source le neurone émetteur
     * @param target le neurone récepteur
     * @param weight le poids initial de la connexion (doit être dans [0, 1])
     */
    public Connection(Neuron source, Neuron target, double weight) {
        this(UUID.randomUUID().toString(), source, target, weight);
    }

    /**
     * Crée une connexion identifiée entre deux neurones avec un poids initial compris dans [0, 1].
     *
     * @param id     identifiant unique de la connexion
     * @param source le neurone émetteur
     * @param target le neurone récepteur
     * @param weight le poids initial de la connexion (doit être dans [0, 1])
     */
    public Connection(String id, Neuron source, Neuron target, double weight) {
        if (id == null || id.isBlank()) {
            throw new InvalidArchitectureException("L'identifiant de la connexion ne peut pas être vide.");
        }
        Objects.requireNonNull(source, "Le neurone source ne peut pas être null.");
        Objects.requireNonNull(target, "Le neurone destination ne peut pas être null.");
        if (source == target) {
            throw new InvalidArchitectureException("Un neurone ne peut pas être connecté à lui-même.");
        }
        if (Double.isNaN(weight) || weight < 0.0 || weight > 1.0) {
            throw new InvalidArchitectureException(
                    "Le poids initial d'une connexion doit être compris entre 0 et 1, reçu : " + weight);
        }
        this.id = id;
        this.source = source;
        this.target = target;
        this.weight = weight;
    }

    public String getId() {
        return id;
    }

    public Neuron getSource() {
        return source;
    }

    public Neuron getTarget() {
        return target;
    }

    public double getWeight() {
        return weight;
    }

    /**
     * Met à jour le poids de la connexion (utilisé notamment lors de la rétropropagation).
     *
     * @param weight nouveau poids
     */
    public void setWeight(double weight) {
        if (Double.isNaN(weight) || Double.isInfinite(weight)) {
            throw new InvalidArchitectureException("Le poids d'une connexion doit être un nombre fini.");
        }
        this.weight = weight;
    }
}

