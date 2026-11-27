package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Représente un neurone artificiel élémentaire.
 * <p>
 * Un neurone possède un identifiant, un biais {@code b}, des connexions entrantes et sortantes,
 * et calcule la somme pondérée {@code S = Σ(Xi * Wi) + b} avant d'appliquer sa fonction d'activation.
 * </p>
 */
public class Neuron {

    private final String id;
    private double bias;
    private double weightedSum;
    private double output;
    private double delta;
    private final List<Connection> incomingConnections = new ArrayList<>();
    private final List<Connection> outgoingConnections = new ArrayList<>();

    /**
     * Crée un neurone avec un identifiant et un biais initial.
     *
     * @param id   identifiant unique du neurone
     * @param bias biais initial {@code b}
     */
    public Neuron(String id, double bias) {
        if (id == null || id.isBlank()) {
            throw new InvalidArchitectureException("L'identifiant du neurone ne peut pas être vide.");
        }
        if (Double.isNaN(bias) || Double.isInfinite(bias)) {
            throw new InvalidArchitectureException("Le biais du neurone doit être un nombre fini.");
        }
        this.id = id;
        this.bias = bias;
    }

    /**
     * Calcule la somme pondérée des entrées reçues via les connexions entrantes :
     * {@code S = Σ(Xi * Wi) + b}.
     *
     * @return la somme pondérée {@code S}
     */
    public double computeWeightedSum() {
        double sum = bias;
        for (Connection connection : incomingConnections) {
            sum += connection.getSource().getOutput() * connection.getWeight();
        }
        this.weightedSum = sum;
        return sum;
    }

    /**
     * Calcule la sortie du neurone à partir de ses connexions entrantes.
     *
     * @return la valeur de sortie du neurone
     */
    public double computeOutput() {
        double sum = computeWeightedSum();
        this.output = sum;
        return this.output;
    }

    /**
     * Enregistre une connexion entrante vers ce neurone.
     *
     * @param connection connexion entrante
     */
    public void addIncomingConnection(Connection connection) {
        Objects.requireNonNull(connection, "La connexion entrante ne peut pas être null.");
        if (connection.getTarget() != this) {
            throw new InvalidArchitectureException("La cible de la connexion doit être ce neurone.");
        }
        if (!incomingConnections.contains(connection)) {
            incomingConnections.add(connection);
        }
    }

    /**
     * Enregistre une connexion sortante depuis ce neurone.
     *
     * @param connection connexion sortante
     */
    public void addOutgoingConnection(Connection connection) {
        Objects.requireNonNull(connection, "La connexion sortante ne peut pas être null.");
        if (connection.getSource() != this) {
            throw new InvalidArchitectureException("La source de la connexion doit être ce neurone.");
        }
        if (!outgoingConnections.contains(connection)) {
            outgoingConnections.add(connection);
        }
    }

    public String getId() {
        return id;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        if (Double.isNaN(bias) || Double.isInfinite(bias)) {
            throw new InvalidArchitectureException("Le biais doit être un nombre fini.");
        }
        this.bias = bias;
    }

    public double getWeightedSum() {
        return weightedSum;
    }

    public double getOutput() {
        return output;
    }

    public void setOutput(double output) {
        this.output = output;
    }

    public double getDelta() {
        return delta;
    }

    public void setDelta(double delta) {
        this.delta = delta;
    }

    public List<Connection> getIncomingConnections() {
        return Collections.unmodifiableList(incomingConnections);
    }

    public List<Connection> getOutgoingConnections() {
        return Collections.unmodifiableList(outgoingConnections);
    }
}

