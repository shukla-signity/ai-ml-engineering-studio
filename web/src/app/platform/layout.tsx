"use client";

import { Building2, ScrollText, Sparkles } from "lucide-react";
import { usePathname } from "next/navigation";
import Shell, { FullPageSpinner } from "@/components/Shell";
import { usePlatformMe, useSignOut } from "@/lib/session";

const nav = [
  { href: "/platform", label: "Companies", icon: <Building2 className="h-4 w-4" />, exact: true },
  { href: "/platform/ai-provider", label: "AI provider", icon: <Sparkles className="h-4 w-4" /> },
  { href: "/platform/audit", label: "Audit log", icon: <ScrollText className="h-4 w-4" /> },
];

export default function PlatformLayout({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const bare = path.startsWith("/platform/login") || path.startsWith("/platform/setup");
  const me = usePlatformMe(!bare);
  const signOut = useSignOut(true);
  if (bare) return <>{children}</>;
  if (!me.data) return <FullPageSpinner />;
  return (
    <Shell brand="Platform owner" nav={nav} who={me.data.email} onSignOut={signOut}>
      {children}
    </Shell>
  );
}
