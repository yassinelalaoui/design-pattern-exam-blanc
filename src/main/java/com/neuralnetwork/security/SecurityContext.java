package com.neuralnetwork.security;

import java.util.Objects;

/**
 * Contexte de sécurité basé sur {@link ThreadLocal} conservant le rôle
 * de l'appelant courant.
 * <p>
 * Note : ce mécanisme illustre un contrôle d'accès applicatif via Spring AOP et
 * ne prétend pas remplacer une infrastructure de sécurité complète (authentification
 * forte, gestion de jetons, chiffrement réseau, etc.).
 * </p>
 */
public final class SecurityContext {

    private static final ThreadLocal<Role> CURRENT_ROLE = new ThreadLocal<>();

    private SecurityContext() {
    }

    public static void setCurrentRole(Role role) {
        Objects.requireNonNull(role, "Le rôle ne peut pas être null.");
        CURRENT_ROLE.set(role);
    }

    public static Role getCurrentRole() {
        return CURRENT_ROLE.get();
    }

    public static void clear() {
        CURRENT_ROLE.remove();
    }
}

