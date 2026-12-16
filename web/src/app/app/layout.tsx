"use client";

import { Bell, Boxes, Database, LayoutDashboard, MessageSquareText, Settings, Sparkles, Target, User } from "lucide-react";
import Shell, { FullPageSpinner } from "@/components/Shell";
import { Notice } from "@/components/ui";
import { useMe, useSignOut } from "@/lib/session";

const nav = [
  { href: "/app", label: "Overview", icon: <LayoutDashboard className="h-4 w-4" />, exact: true },
  { href: "/app/datasets", label: "Datasets", icon: <Database className="h-4 w-4" /> },
  { href: "/app/goal", label: "Describe your goal", icon: <MessageSquareText className="h-4 w-4" /> },
  { href: "/app/train", label: "Train", icon: <Target className="h-4 w-4" /> },
  { href: "/app/models", label: "Models", icon: <Boxes className="h-4 w-4" /> },
  { href: "/app/predict", label: "Predict", icon: <Sparkles className="h-4 w-4" /> },
  { href: "/app/monitoring", label: "Monitoring", icon: <Bell className="h-4 w-4" /> },
  { href: "/app/settings", label: "Settings", icon: <Settings className="h-4 w-4" /> },
  { href: "/app/account", label: "Account", icon: <User className="h-4 w-4" /> },
];

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const me = useMe();
  const signOut = useSignOut();
  if (!me.data) return <FullPageSpinner />;
  return (
    <Shell
      brand="AI/ML Studio"
      nav={nav}
      who={`${me.data.email} · ${me.data.role}`}
      onSignOut={signOut}
      banner={
        me.data.suspended ? (
          <div className="px-6 pt-4">
            <Notice>This workspace is suspended by the platform owner. You can't use it until it is reactivated.</Notice>
          </div>
        ) : undefined
      }
    >
      {children}
    </Shell>
  );
}
