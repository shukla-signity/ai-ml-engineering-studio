"use client";

import clsx from "clsx";
import { LogOut } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { Spinner } from "./ui";

export type NavItem = { href: string; label: string; icon: ReactNode; exact?: boolean };

export default function Shell({
  brand,
  nav,
  who,
  onSignOut,
  banner,
  children,
}: {
  brand: string;
  nav: NavItem[];
  who: string;
  onSignOut: () => void;
  banner?: ReactNode;
  children: ReactNode;
}) {
  const path = usePathname();
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-line bg-surface md:flex">
        <div className="px-5 py-5 text-sm font-semibold tracking-tight">{brand}</div>
        <nav className="min-h-0 flex-1 space-y-1 overflow-y-auto px-3" aria-label="Main">
          {nav.map((n) => {
            const active = n.exact ? path === n.href : path.startsWith(n.href);
            return (
              <Link
                key={n.href}
                href={n.href}
                aria-current={active ? "page" : undefined}
                className={clsx(
                  "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm",
                  active ? "bg-brand/10 font-medium text-brand" : "text-muted hover:bg-bg hover:text-ink",
                )}
              >
                {n.icon}
                {n.label}
              </Link>
            );
          })}
        </nav>
        <div className="border-t border-line p-3">
          <div className="truncate px-2 pb-2 text-xs text-muted" title={who}>{who}</div>
          <button onClick={onSignOut} className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-sm text-muted hover:bg-bg hover:text-ink">
            <LogOut className="h-4 w-4" /> Sign out
          </button>
        </div>
      </aside>
      <main className="min-w-0 flex-1">
        <header className="sticky top-0 z-10 border-b border-line bg-surface md:hidden">
          <div className="flex items-center justify-between gap-3 px-4 py-3">
            <div className="min-w-0">
              <div className="text-sm font-semibold tracking-tight">{brand}</div>
              <div className="truncate text-xs text-muted" title={who}>{who}</div>
            </div>
            <button onClick={onSignOut} className="flex shrink-0 items-center gap-1.5 rounded-lg border border-line px-3 py-1.5 text-sm text-muted hover:bg-bg hover:text-ink">
              <LogOut className="h-4 w-4" /> Sign out
            </button>
          </div>
          <nav className="flex gap-1 overflow-x-auto px-3 pb-2" aria-label="Main (mobile)">
            {nav.map((n) => {
              const active = n.exact ? path === n.href : path.startsWith(n.href);
              return (
                <Link
                  key={n.href}
                  href={n.href}
                  aria-current={active ? "page" : undefined}
                  className={clsx(
                    "flex shrink-0 items-center gap-2 rounded-lg px-3 py-1.5 text-sm",
                    active ? "bg-brand/10 font-medium text-brand" : "text-muted hover:bg-bg hover:text-ink",
                  )}
                >
                  {n.icon}
                  {n.label}
                </Link>
              );
            })}
          </nav>
        </header>
        {banner}
        <div className="mx-auto max-w-6xl px-6 py-8">{children}</div>
      </main>
    </div>
  );
}

export function FullPageSpinner() {
  return (
    <div className="flex min-h-screen items-center justify-center">
      <Spinner />
    </div>
  );
}

export function AuthCard({ title, sub, children }: { title: string; sub?: string; children: ReactNode }) {
  return (
    <div className="flex min-h-screen items-center justify-center px-4">
      <div className="w-full max-w-sm space-y-6">
        <div>
          <div className="text-xs font-semibold uppercase tracking-widest text-brand">AI/ML Engineering Studio</div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight">{title}</h1>
          {sub && <p className="mt-1 text-sm text-muted">{sub}</p>}
        </div>
        <div className="rounded-xl border border-line bg-surface p-6 shadow-sm">{children}</div>
      </div>
    </div>
  );
}
