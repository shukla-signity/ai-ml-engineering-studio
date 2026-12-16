"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { api, ApiError, Me, PlatformMe, setCsrf } from "./api";

/** The signed-in company user, or null. Redirects to /login when there is none. */
export function useMe(required = true) {
  const router = useRouter();
  const q = useQuery({
    queryKey: ["me"],
    queryFn: async () => {
      try {
        const me = await api<Me>("/me");
        setCsrf(me.csrf_token ?? null);
        return me;
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return null;
        throw e;
      }
    },
    staleTime: 60_000,
  });
  useEffect(() => {
    if (required && q.isSuccess && q.data === null) router.replace("/login");
  }, [required, q.isSuccess, q.data, router]);
  return q;
}

/** `redirect` is off on the login and first-time setup pages, which are meant to be seen signed out. */
export function usePlatformMe(redirect = true) {
  const router = useRouter();
  const q = useQuery({
    queryKey: ["platform-me"],
    queryFn: async () => {
      try {
        const me = await api<PlatformMe>("/platform/me");
        setCsrf(me.csrf_token);
        return me;
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return null;
        throw e;
      }
    },
    staleTime: 60_000,
  });
  useEffect(() => {
    if (redirect && q.isSuccess && q.data === null) router.replace("/platform/login");
  }, [redirect, q.isSuccess, q.data, router]);
  return q;
}

export function useSignOut(platform = false) {
  const qc = useQueryClient();
  const router = useRouter();
  return async () => {
    try {
      await api(platform ? "/platform/auth/logout" : "/auth/logout", { method: "POST" });
    } finally {
      setCsrf(null);
      qc.clear();
      router.replace(platform ? "/platform/login" : "/login");
    }
  };
}
