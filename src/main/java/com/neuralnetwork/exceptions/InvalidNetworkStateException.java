package com.neuralnetwork.exceptions;

/**
 * Exception levée lorsqu'une opération est invoquée dans un état du réseau
 * qui ne l'autorise pas (ex. appeler {@code predict()} avant l'entraînement).
 */
public class InvalidNetworkStateException extends RuntimeException {

    public InvalidNetworkStateException(String message) {
        super(message);
    }
}

