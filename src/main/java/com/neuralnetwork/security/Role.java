package com.neuralnetwork.security;

/**
 * Rôles applicatifs utilisés pour le contrôle d'accès par aspect (RBAC).
 * <ul>
 *     <li>{@link #ADMIN} : modifications structurelles, entraînement et prédiction.</li>
 *     <li>{@link #TRAINER} : entraînement ({@code fit}, {@code train}) et prédiction.</li>
 *     <li>{@link #USER} : prédiction ({@code predict}) uniquement.</li>
 * </ul>
 */
public enum Role {
    ADMIN,
    TRAINER,
    USER
}

