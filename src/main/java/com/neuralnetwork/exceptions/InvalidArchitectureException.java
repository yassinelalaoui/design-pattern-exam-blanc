package com.neuralnetwork.exceptions;

/**
 * Exception levée lorsqu'une opération viole les contraintes structurelles ou dimensionnelles
 * du réseau de neurones (ordre des couches, dimensions d'entrée, poids initiaux, etc.).
 */
public class InvalidArchitectureException extends RuntimeException {

    public InvalidArchitectureException(String message) {
        super(message);
    }

    public InvalidArchitectureException(String message, Throwable cause) {
        super(message, cause);
    }
}

