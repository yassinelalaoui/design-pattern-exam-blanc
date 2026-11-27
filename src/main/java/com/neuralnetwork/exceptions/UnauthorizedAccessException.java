package com.neuralnetwork.exceptions;

/**
 * Exception levée lorsqu'un utilisateur ne dispose pas du rôle requis
 * pour exécuter une opération protégée sur le réseau de neurones.
 */
public class UnauthorizedAccessException extends RuntimeException {

    public UnauthorizedAccessException(String message) {
        super(message);
    }
}

