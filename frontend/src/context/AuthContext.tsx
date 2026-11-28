import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  authApi,
  clearSessionStorage,
  getToken,
  setSessionStorage,
  setUnauthorizedHandler,
  userApi,
} from "../api";
import type { UserSummary } from "../types";
import { useToast } from "./ToastContext";

type AuthContextValue = {
  user: UserSummary | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (fullName: string, email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [user, setUser] = useState<UserSummary | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(() => Boolean(getToken()));

  const refreshUser = useCallback(async () => {
    if (!getToken()) {
      setUser(null);
      setIsLoading(false);
      return;
    }
    try {
      const me = await userApi.me();
      setUser(me);
      localStorage.setItem("healthwise_name", me.full_name);
      localStorage.setItem("healthwise_role", me.role);
    } catch {
      setUser(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      setUser(null);
      showToast("Your session has expired. Please sign in again.", "info");
      navigate("/login?expired=1", { replace: true });
    });
    return () => setUnauthorizedHandler(null);
  }, [navigate, showToast]);

  useEffect(() => {
    void refreshUser();
  }, [refreshUser]);

  const login = useCallback(
    async (email: string, password: string) => {
      const res = await authApi.login({ email, password });
      setSessionStorage(res.access_token, res.full_name, res.role);
      await refreshUser();
    },
    [refreshUser],
  );

  const register = useCallback(
    async (fullName: string, email: string, password: string) => {
      const res = await authApi.register({ full_name: fullName, email, password });
      setSessionStorage(res.access_token, res.full_name, res.role);
      await refreshUser();
    },
    [refreshUser],
  );

  const logout = useCallback(async () => {
    try {
      if (getToken()) {
        await authApi.logout();
      }
    } catch {
      // Clear local session regardless if token already expired.
    } finally {
      clearSessionStorage();
      setUser(null);
      showToast("You have been signed out.", "info");
      navigate("/", { replace: true });
    }
  }, [navigate, showToast]);

  return (
    <AuthContext.Provider
      value={{
        user,
        isAuthenticated: Boolean(getToken()),
        isLoading,
        login,
        register,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    return {
      user: null,
      isAuthenticated: Boolean(getToken()),
      isLoading: false,
      login: async () => undefined,
      register: async () => undefined,
      logout: async () => {
        clearSessionStorage();
      },
      refreshUser: async () => undefined,
    };
  }
  return ctx;
}
